# NanoChat Architecture

## Project Structure

```
nanochat/
├── nanochat/                       # Core package (~4,000 LOC)
│   ├── gpt.py                      # GPT Transformer model (GQA, RoPE, ReLU², RMSNorm)
│   ├── engine.py                   # Inference engine (KV cache, streaming generation)
│   ├── tokenizer.py                # BPE tokenizer (training + inference)
│   ├── optim.py                    # Optimizer (AdamW + Muon)
│   ├── dataloader.py               # Distributed data loader (BOS-aligned packing)
│   ├── dataset.py                  # Pretraining dataset management (FineWeb-Edu)
│   ├── checkpoint_manager.py       # Model/optimizer state save/load
│   ├── common.py                   # Utilities (DDP init, logging, device)
│   ├── core_eval.py                # CORE metric evaluation (ARC, MMLU, etc.)
│   ├── loss_eval.py                # Bits-per-byte loss evaluation
│   ├── execution.py                # Sandboxed Python execution (GSM8K tool use)
│   ├── report.py                   # Training report generation
│   ├── flash_attention.py          # Flash Attention 3 integration
│   ├── fp8.py                      # FP8 training support
│   └── ui.html                     # Frontend chat UI (HTML/CSS/JS)
│
├── scripts/                        # Entry points
│   ├── tok_train.py                # Step 1: Train BPE tokenizer
│   ├── tok_eval.py                 # Evaluate tokenizer
│   ├── base_train.py               # Step 2: Pretrain base model
│   ├── base_eval.py                # Evaluate base model
│   ├── chat_sft.py                 # Step 3: Supervised fine-tuning
│   ├── chat_rl.py                  # Step 4: Reinforcement learning (GRPO)
│   ├── chat_eval.py                # Evaluate chat model
│   ├── chat_cli.py                 # CLI chat interface
│   └── chat_web.py                 # Web server (FastAPI + multi-GPU)
│
├── tasks/                          # Evaluation task definitions
│   ├── common.py                   # Task base classes
│   ├── gsm8k.py                    # Math problem solving
│   ├── mmlu.py                     # Multiple choice knowledge
│   ├── arc.py                      # Science reasoning
│   ├── humaneval.py                # Code generation
│   ├── spellingbee.py              # Spelling/counting
│   ├── smoltalk.py                 # Conversation dataset
│   └── customjson.py               # Custom JSON task format
│
├── runs/                           # Training shell scripts
│   ├── speedrun.sh                 # Full GPT-2 pipeline (~3 hrs, 8xH100)
│   ├── scaling_laws.sh             # Scaling experiments
│   ├── miniseries.sh               # Multi-model training
│   └── runcpu.sh                   # CPU/MPS training example
│
├── tests/                          # Test suite
└── dev/                            # Development utilities
```

---

## End-to-End Training Pipeline

```mermaid
flowchart TD
    subgraph STEP1["Step 1: Tokenizer Training"]
        A1[Raw Text Corpus] --> A2[tok_train.py]
        A2 --> A3[BPE Tokenizer<br/>vocab_size=32768]
    end

    subgraph STEP2["Step 2: Pretraining"]
        B1[FineWeb-Edu 100B<br/>1823 Parquet Shards] --> B2[dataloader.py<br/>BOS-aligned packing]
        B2 --> B3[base_train.py<br/>DDP multi-GPU]
        B3 --> B4[Base Model Checkpoint]
    end

    subgraph STEP3["Step 3: Supervised Fine-Tuning"]
        C1[Task Mixture<br/>MMLU + GSM8K + SmolTalk] --> C2[chat_sft.py]
        C2 --> C3[SFT Model Checkpoint]
    end

    subgraph STEP4["Step 4: Reinforcement Learning"]
        D1[GSM8K Problems] --> D2[chat_rl.py<br/>GRPO-style]
        D2 --> D3[RL Model Checkpoint]
    end

    subgraph STEP5["Step 5: Deployment"]
        E1[chat_web.py<br/>FastAPI Server]
        E2[chat_cli.py<br/>Terminal Chat]
    end

    A3 --> B3
    B4 --> C2
    C3 --> D2
    C3 --> E1
    C3 --> E2
    D3 --> E1
    D3 --> E2
```

---

## Model Architecture (gpt.py)

```mermaid
flowchart TD
    subgraph GPT["GPT Transformer"]
        IN[Input Token IDs] --> EMB[Token Embedding<br/>wte: vocab → n_embd]
        EMB --> BLOCKS

        subgraph BLOCKS["Transformer Blocks × n_layer"]
            direction TB
            subgraph ATTN["Self-Attention"]
                QKV[Linear → Q, K, V<br/>Group-Query Attention] --> ROPE[RoPE<br/>Rotary Position Embedding]
                ROPE --> FA[Flash Attention 3<br/>or SDPA fallback]
                FA --> OPROJ[Output Projection]
            end

            subgraph MLP["Feed-Forward"]
                UP[Up Projection<br/>n_embd → 4×n_embd] --> ACT[ReLU²<br/>Squared ReLU]
                ACT --> DOWN[Down Projection<br/>4×n_embd → n_embd]
            end

            NORM1[RMSNorm] --> ATTN --> RES1["+ Residual<br/>(resid_lambda)"]
            RES1 --> NORM2[RMSNorm] --> MLP --> RES2["+ Residual<br/>(resid_lambda)"]
        end

        BLOCKS --> FNORM[Final RMSNorm]
        FNORM --> HEAD[LM Head<br/>n_embd → vocab<br/>untied weights]
        HEAD --> OUT[Logits]
    end

    style GPT fill:#1a1a2e,color:#fff
    style BLOCKS fill:#16213e,color:#fff
    style ATTN fill:#0f3460,color:#fff
    style MLP fill:#0f3460,color:#fff
```

---

## Training Loop (base_train.py)

```mermaid
flowchart TD
    START[Initialize Model + Optimizer<br/>DDP Setup] --> LOAD{Resume from<br/>checkpoint?}
    LOAD -->|Yes| RESTORE[Load model_XXXXXX.pt<br/>+ optim state]
    LOAD -->|No| LOOP
    RESTORE --> LOOP

    subgraph LOOP["Training Loop"]
        direction TB
        FETCH[Fetch Batch from DataLoader<br/>BOS-aligned packed sequences] --> FWD[Forward Pass<br/>bfloat16 autocast]
        FWD --> LOSS[Cross-Entropy Loss]
        LOSS --> BWD[Backward Pass<br/>Gradient Accumulation]
        BWD --> CLIP[Gradient Clipping]
        CLIP --> OPT[Optimizer Step<br/>Muon matrices + AdamW embeddings]
        OPT --> SCHED[Learning Rate Schedule<br/>warmup → constant → warmdown]
        SCHED --> EVAL{Eval<br/>interval?}

        EVAL -->|Every 250 steps| VALBPB[Validation BPB<br/>loss_eval.py]
        EVAL -->|Every 2000 steps| CORE[CORE Metric<br/>core_eval.py]
        EVAL -->|No| CKPT

        VALBPB --> CKPT
        CORE --> CKPT

        CKPT{Checkpoint<br/>interval?} -->|Yes| SAVE[Save model + optim<br/>checkpoint_manager.py]
        CKPT -->|No| NEXT{More<br/>iterations?}
        SAVE --> NEXT
        NEXT -->|Yes| FETCH
    end

    NEXT -->|No| DONE[Training Complete<br/>Final Checkpoint]
```

---

## Inference & Serving (chat_web.py + engine.py)

```mermaid
flowchart TD
    subgraph CLIENT["Client"]
        UI[Browser UI<br/>ui.html] -->|POST /chat/completions| API
        CLI[chat_cli.py] -->|Direct call| ENG
    end

    subgraph SERVER["FastAPI Server (chat_web.py)"]
        API["/chat/completions"<br/>Validate & sanitize] --> QUEUE[Worker Pool<br/>Async Queue]
        QUEUE --> W1[Worker GPU 0]
        QUEUE --> W2[Worker GPU 1]
        QUEUE --> WN[Worker GPU N]
    end

    subgraph WORKER["Worker (per GPU)"]
        direction TB
        W1 --> TOK[Tokenizer<br/>Encode messages]
        TOK --> ENG[Engine<br/>KV Cache Management]

        subgraph GEN["Token Generation Loop"]
            direction TB
            PREFILL[Prefill: Process prompt<br/>Build KV cache] --> DECODE[Decode: Generate 1 token]
            DECODE --> CHECK{Stop token<br/>or max_tokens?}
            CHECK -->|No| STREAM[Stream token via SSE<br/>UTF-8 boundary check]
            STREAM --> DECODE
            CHECK -->|Yes| FINISH[Done]
        end

        ENG --> GEN
    end

    GEN -->|SSE stream| UI

    subgraph ENDPOINTS["Other Endpoints"]
        H["/health" → Worker pool status]
        S["/stats" → GPU utilization]
        R["/" → Serve ui.html]
    end
```

---

## Data Flow: Pretraining

```mermaid
flowchart LR
    subgraph SOURCE["Data Source"]
        HF[HuggingFace Hub<br/>fineweb-edu-100b]
    end

    subgraph STORAGE["Local Cache"]
        PQ[Parquet Shards<br/>~/.cache/nanochat/base_data/]
    end

    subgraph LOADER["DataLoader (dataloader.py)"]
        SHARD[Shard Assignment<br/>per DDP rank] --> READ[Read Parquet<br/>Row Groups]
        READ --> TOKENIZE[Tokenize Text<br/>→ token IDs]
        TOKENIZE --> PACK["BOS-Aligned Packing<br/>Best-fit bin packing<br/>100% utilization"]
        PACK --> BATCH["Batch Assembly<br/>(inputs, targets)<br/>pinned memory"]
    end

    subgraph GPU["GPU"]
        TRAIN[Model Forward/Backward]
    end

    HF -->|Download on demand| PQ
    PQ --> SHARD
    BATCH --> TRAIN
```

---

## Data Flow: Fine-Tuning (chat_sft.py)

```mermaid
flowchart TD
    subgraph TASKS["Task Sources"]
        MMLU_T[MMLU<br/>60K × 3 epochs]
        GSM_T[GSM8K<br/>8K × 4 epochs]
        SMOL_T[SmolTalk<br/>100K+ examples]
        CUSTOM[Custom JSON<br/>user-defined]
    end

    subgraph FORMAT["Conversation Format"]
        FMT["&lt;|bos|&gt;&lt;|user_start|&gt;{msg}&lt;|user_end|&gt;<br/>&lt;|assistant_start|&gt;{reply}&lt;|assistant_end|&gt;"]
    end

    subgraph TRAIN["Training"]
        MIX[Shuffle & Mix Tasks] --> BATCH[Batch Formation]
        BATCH --> FWD[Forward Pass]
        FWD --> LOSS["Loss on assistant tokens only<br/>(masked user tokens)"]
        LOSS --> BWD[Backward + Optimize]
    end

    subgraph EVAL_LOOP["Periodic Evaluation"]
        EVAL_GEN[Generative Tasks<br/>GSM8K, HumanEval]
        EVAL_CAT[Categorical Tasks<br/>MMLU, ARC]
    end

    MMLU_T --> FMT
    GSM_T --> FMT
    SMOL_T --> FMT
    CUSTOM --> FMT
    FMT --> MIX
    BWD -->|Every N steps| EVAL_LOOP
```

---

## Reinforcement Learning (chat_rl.py)

```mermaid
flowchart TD
    subgraph GRPO["GRPO Training Loop"]
        PROB[Sample Problem<br/>from GSM8K] --> GEN[Generate K=16 samples<br/>per problem]
        GEN --> VERIFY[Verify Answers<br/>execution.py sandbox]
        VERIFY --> REWARD{Compute Rewards<br/>correct=1, wrong=0}
        REWARD --> ADV[Compute Advantages<br/>normalize within group]
        ADV --> POLICY[Policy Gradient Update<br/>clipped ratio × advantage]
        POLICY --> KL[KL Penalty<br/>vs reference model]
        KL --> UPDATE[Optimizer Step]
        UPDATE --> PROB
    end
```

---

## Optimizer Architecture (optim.py)

```mermaid
flowchart TD
    subgraph OPT["Hybrid Optimizer"]
        PARAMS[Model Parameters]

        PARAMS -->|Embedding & 1D params| ADAM[AdamW<br/>Standard optimizer<br/>lr from --embedding-lr]
        PARAMS -->|Weight matrices ≥2D| MUON[Muon Optimizer<br/>Momentum + Newton-Schulz<br/>orthogonalization<br/>lr from --matrix-lr]

        ADAM --> FUSED[torch.compile fused kernels]
        MUON --> FUSED

        subgraph SCHEDULE["Learning Rate Schedule"]
            WARM[Warmup<br/>Linear ramp] --> CONST[Constant]
            CONST --> DOWN[Warmdown<br/>Cosine decay to 0.1×]
        end

        FUSED --> SCHEDULE
    end
```

---

## Checkpoint & Storage Layout

```
~/.cache/nanochat/
├── {model_tag}/                    # e.g., "d24"
│   ├── model_000000.pt             # Initial checkpoint
│   ├── model_010000.pt             # Step 10000
│   ├── model_200000.pt             # Final
│   ├── meta_000000.json            # Config + hyperparams
│   ├── meta_010000.json
│   ├── optim_010000_rank0.pt       # Optimizer state (sharded per rank)
│   ├── optim_010000_rank1.pt
│   └── ...
├── base_data/
│   ├── shard_00000.parquet         # FineWeb-Edu shards
│   ├── shard_00001.parquet
│   └── ... (1823 shards)
└── tokenizer/
    └── tokenizer.json              # BPE vocabulary (32768 tokens)
```

---

## Evaluation Framework

```mermaid
flowchart TD
    subgraph BASE_EVAL["Base Model Evaluation (base_eval.py)"]
        BE1[CORE Metric<br/>ARC + MMLU + OBQA + Winogrande]
        BE2[Validation BPB<br/>Bits per Byte]
        BE3[Sample Generation<br/>Qualitative inspection]
    end

    subgraph CHAT_EVAL["Chat Model Evaluation (chat_eval.py)"]
        subgraph GEN_EVAL["Generative (1 sample)"]
            CE1[GSM8K → Math accuracy]
            CE2[HumanEval → Code pass@k]
            CE3[SpellingBee → Exact match]
        end

        subgraph CAT_EVAL["Categorical (best of k)"]
            CE4[MMLU → Multiple choice]
            CE5[ARC → Science reasoning]
        end
    end

    MODEL[Model Checkpoint] --> BASE_EVAL
    MODEL --> CHAT_EVAL
```

---

## Model Scaling via --depth

| Depth | ~Params | Equivalent | Use Case |
|-------|---------|------------|----------|
| 4     | 0.13M   | Tiny       | CPU testing |
| 12    | ~110M   | GPT-1      | Quick experiments |
| 16    | ~200M   | Medium     | Intermediate |
| 20    | ~350M   | Small+     | Moderate quality |
| **24**| **~600M**| **GPT-2**  | **Speedrun target** |
| 26    | ~800M   | GPT-2+     | Better than GPT-2 |
| 32    | ~1.3B   | Large      | Higher quality |

All hyperparameters auto-tune from `--depth`:
- `model_dim = depth × 64`
- `num_heads = model_dim / head_dim`
- Learning rates, batch sizes, steps scale accordingly

@dataclass
class Config:
    # --- Daten ---------------------------------------------------------------
    data_root: str = "/content/drive/MyDrive/turntaking/data"
    audio_dir: str = "audio"     # <session>.wav|.flac  Stereo: Kanal 0 = Sprecher A, Kanal 1 = Sprecher B
    mimi_dir: str = "mimi"       # <session>.npy|.pt|.npz  int, (2, Q, T) bzw. (Q, T) @ 12,5 Hz
    stt_dir: str = "stt"         # <session>.json  (Formate: siehe Abschnitt 3)
    vad_dir: str = ""            # optional: <session>.json {"0": [[s,e],..], "1": [..]}; leer = aus STT-Wörtern
    work_dir: str = "/content/drive/MyDrive/turntaking/work"
    split: tuple = (0.8, 0.1, 0.1)   # Train/Val/Test – getrennt nach Session!

    # --- Kyutai STT (Lookup-Table) --------------------------------------------
    stt_hf_repo: str = "kyutai/stt-1b-en_fr"
    stt_delay_s: float = 0.5     # Verzögerung, mit der STT ein Wort ausgibt (Kausalität!)
    n_q: int = 8                 # wie viele Mimi-Codebooks in den Kontext gehen (<= Daten)
    mimi_frame_hz: float = 12.5

    # --- VAP --------------------------------------------------------------------
    vap_checkpoint: str = ""     # leer = automatisch im geklonten Repo suchen
    vap_sr: int = 16000
    vap_frame_hz: int = 50
    vap_window_s: float = 20.0   # "max latest 20 seconds"
    horizon_s: float = 2.0       # VAP-Projektionsfenster (0,2+0,4+0,6+0,8 s)

    # --- Context Encoder ---------------------------------------------------------
    history_s: float = 300.0     # Gesprächshistorie für den Encoder (>> 20 s)
    ctx_use_audio: bool = True   # Ablation: nur Text / nur Audio
    ctx_use_text: bool = True
    use_stt_audio_emb: bool = True   # False = Mimi-Embeddings neu lernen statt aus STT leihen
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4
    dropout: float = 0.1
    fusion_points: tuple = ("pre_ar", "post_ar")   # wo der Kontext in VAP eingespeist wird
    v2_gate_init: float = 1.0    # V2: untrainierter Adapter, voll aufgedreht

    # --- Context-Bucket (inkrementeller Encoder-Cache) --------------------------------
    eval_with_bucket: bool = True    # Evaluation wie live: jede Tonspur einmal kodieren, Zustände wiederverwenden
    persist_buckets: bool = True     # Buckets auf Platte (work_dir/buckets), Schlüssel = Spur + Encoder-Gewichte
    bucket_chunk: int = 256          # Frames pro Verarbeitungsschritt beim Offline-Befüllen

    # --- Training ------------------------------------------------------------------
    finetune_vap: str = "top"    # "none" = nur Encoder+Adapter | "top" = + Cross-Transformer & Heads | "all"
    epochs: int = 5
    samples_per_epoch: int = 8000
    batch_size: int = 8
    eval_batch_size: int = 16
    lr_ctx: float = 3e-4
    lr_vap: float = 1e-5
    weight_decay: float = 0.01
    vad_loss_weight: float = 1.0
    num_workers: int = 2
    run_control: bool = True     # V1b (Finetuning ohne Kontext) mitlaufen lassen

    # --- Evaluation ----------------------------------------------------------------
    eval_step_s: float = 5.0     # Sliding Window: pro Fenster werden die letzten 5 s gewertet
    val_step_s: float = 10.0
    ev_min_silence_s: float = 0.25   # Mindestpause für Shift/Hold-Events
    ev_pre_s: float = 1.0            # davor: nur ein Sprecher aktiv
    ev_eval_s: float = 0.2           # über die ersten 0,2 s der Pause wird gemittelt
    pred_window_s: float = 0.5       # Shift-Vorhersage: letzte 0,5 s vor der Pause

    seed: int = 42
    debug: bool = True               # Kurztest; für echte Läufe auf False

    @property
    def history_frames(self): return int(round(self.history_s * self.mimi_frame_hz))
    @property
    def vap_frames(self): return int(round(self.vap_window_s * self.vap_frame_hz))
    @property
    def horizon_frames(self): return int(round(self.horizon_s * self.vap_frame_hz))

# PREREG Lauf 12 (ideenmotor [NEXT] lauf12_scale_posthoc_probes, 20:57) — eval-only
Kein Training, nur bestehende scale-ckpts (experiments_scale/results_scale, 4/4).

## Frage
Tritt die h->z-Verdraengung von pos_y (Lauf 10) auch bei ViT-S/16 @96px CIFAR auf? Sitzt pos_y in irgendeinem Layer von h?

## Design
Pro ckpt (baseline/split_uniform x s0/s1), Shapes-Eval 20k @96px: Layer-Sweep ueber alle 12 h_l (mean-pool je Block) -> MLP-R2 + lin-R2 pos_x/pos_y; z: lin/MLP-R2 pos_y; PCA-Top10 h vs pos_y; FFT pos_y-Sweep auf z.

## Kriterien
1. max ueber Layer von h_lin/h_mlp pos_y — wo sitzt pos in h (falls ueberhaupt; Skala zeigte h_posy -0.08..-0.14 am Final-Layer).
2. z_lin pos_y und PCA-Korr — Verdrängung h->z auf Skala?
3. Vergleich baseline vs split_uniform innerhalb scale.

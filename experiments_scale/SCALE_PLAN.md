# SCALE_PLAN (20:00-Cron 28d1659b, vorbereitet 16:42)

## Ziel
Skalierungstest des JEPA-Ansatzes ueber die Spielzeug-Shapes hinaus: ViT-S/16 auf CIFAR-10.

## Config (Preset "scale" in jepa_subspace/run_all.py)
- ViT-S/16: dim 384, depth 12, heads 6, patch 16, img 96px (CIFAR-10 32px wird per `cifar_up` auf 96px upgesampled; 224px/ImageNet wäre Download-Gewicht — Fallback laut Cron)
- z_dim 128, fac_dim 6 + fac-head, proj_hidden 768
- batch_per_domain 64, n_views 2, AMP, lr 3e-4, lam 0.05, warmup 400, steps 4000 (~100 Epochen bei b=64 ueber 50k: 4000*64/50000 = 5.1 Epochen — Steps werden nach Smoke-Benchmark ggf. angehoben, Ziel max ~8h GPU)
- Bedingungen: baseline, split_uniform; Seeds 0 1

## Launch (20:00, GPU muss frei sein, kein STOPP_FLAG)
```
cd <PROJECT_ROOT>
.venv/Scripts/python.exe -u -m jepa_subspace.run_all --preset scale --amp \
  --conditions baseline split_uniform --seeds 0 1 \
  --out experiments_scale/results_scale > experiments_scale/scale_stdout.log 2> experiments_scale/scale_stderr.log
```
Vorher Smoke: `--preset scale --steps 30` um sec/step zu messen und steps ggf. anzupassen.

## Eval nach Lauf
- run_all schreibt report + results.json je Run (linear probe CIFAR + Shapes-Probes via jepa_subspace.evaluate)
- Vergleichstabelle + Paper-Werte in experiments_scale/ERGEBNIS_SCALE.md
- ABSPRACHEN.md Eintrag + Aufseher informieren

## Abbruchbedingung
Lauf 4 night fertig? (ja, 18/18 + ERGEBNIS_LAUF4.md). STOPP_FLAG? -> nicht starten. GPU belegt? -> nicht starten.

# BEGRIFFE (Stand 05.12. 18:25, Cloud)
Fachbegriffe aus der Literatur (englisch), Erklärung deutsch. In neuen Texten nur die Begriffe vor dem Doppelpunkt. "alt:" nur zum Lesen alter Dateien. Code-Namen bleiben. [..] = Quelle, Liste am Ende.

## Modell
- encoder / representation h: Backbone (ViT), h = f(x). Probes für Downstream messen auf h. [SimCLR]
- projection head / embedding z: z = g(h). Hier wirken die Losses. [SimCLR; LeJEPA: "embedding"]
- predictor: sagt z der zweiten Ansicht aus z der ersten voraus. [LeJEPA]
- factor subspace: die letzten 5 Dimensionen von z, je eine pro Faktor gedacht. Eigener Begriff, kein Standard. alt: fac head, Unterraum.
- latent dimension z_i: eine Dimension im factor subspace. alt: Schublade, fac-Achse.

## Daten
- factor of variation (ground-truth factor): scale, pos_x, pos_y, hue, bg. alt: Faktor. [Locatello 2019]
- data-generating process (DGP), factor distribution: wie die Faktoren beim Rendern verteilt sind. alt: Welt. [Zimmermann 2021]
  - uniform factors: alle Faktoren gleichverteilt. Gilt auch für Lauf 6 bis 16 (alt: Mischwelt): dort waren nur die Labels Laplace-transformiert, die Bilder uniform.
  - Laplace factors: scale und bg im Bild abgeschnittene Laplace-Verteilung (b = 0.1 x Bereich), Rest uniform. Ab Lauf 18 (Code: Welt B).
- dSprites, CIFAR-10. scale-up run: ViT-S, CIFAR-10 + Shapes, bis 40k Schritte. alt: Skala, Sprosse 2.

## Regularisierung
- SIGReg (Sketched Isotropic Gaussian Regularization): Epps-Pulley-Test auf zufälligen 1D-Projektionen, Ziel isotrope Gauss-Verteilung. Wirkt auf den Rest von z. [LeJEPA]
- target distribution (in VAE/ICA: prior, source model): Zielverteilung je latent dimension, per Epps-Pulley-Test pro Achse. alt: Zielform, Regel, rule.
  - uniform prior: sub-Gaussian. alt: gleich, flach, split_uniform.
  - Laplace prior: super-Gaussian. alt: spitz, alles Laplace, all_laplace.
  - Gaussian prior. alt: Gauss, Glocke.
  - mixed prior: 2x Laplace (scale, bg) + 3x uniform, also gemischt sub-/super-Gaussian [Lee 1999]. alt: passend, matched, gemischt.
  - no prior: keine Zielverteilung auf dem factor subspace (Ablation). alt: keine, delta_only, only, baseline, Kontrollarm.
- matched prior / mismatched prior: target distribution gleich / ungleich der factor distribution. Achtung: In Lauf 6 bis 16 war der mixed prior mismatched (Bilder uniform).
- total correlation (TC): statistische Abhängigkeit zwischen latent dimensions. independence_reg und shuffle_independence_reg sollen sie senken. Der Shuffle ist der permutation trick (jede Dimension über den Batch permutieren = Produkt der Marginalen). alt: dep, Vermischung, Falten. [FactorVAE]

## Training
- transformation-conditioned predictor: der Predictor bekommt delta = wahre Faktoränderung zwischen den Ansichten [SIE]. Im World-Model-Sprachgebrauch: action-conditioned [V-JEPA 2]. Das ist Überwachung, stärker als die weak supervision bei Locatello 2020 (dort ist unbekannt, welche Faktoren sich ändern). alt: Bewegungs-Hinweis, delta-Pred.
- unconditioned predictor: der Predictor bekommt Nullen statt delta (Lauf 18).
- random seed, smoke test, pilot run, full run. alt: Kurztest, Nacht.
- complete collapse: alle Embeddings auf einem Punkt. dimensional collapse: Embeddings nutzen nur einen Unterraum. alt: Kollaps. [Jing 2022]

## Messung
- MCC (mean correlation coefficient): mittlere |Korrelation| zwischen latent dimensions und Faktoren nach bester Zuordnung (linear sum assignment). [iVAE]
  - Spearman-MCC: Hauptmaß. Rangkorrelation gegen die gerenderten Faktoren. Prüft Wiederfinden bis auf Permutation und monotone Transformation je Dimension. alt: Sortierung, mcc_rank, fair.
  - Pearson-MCC (labels): alte Messung von CC3 gegen die Labels (sub_mcc). Nur zum Vergleich. alt: Sortierung (CC3, alt).
- probe: Leser auf eingefrorenen Features, ändert das Modell nicht. [Alain 2016]
  - MLP probe R² pos_y (h). alt: h_posy, Position im Backbone. Dasselbe für pos_x.
  - linear probe R² pos_y (z). alt: z_posy, full_posy, Position in z.
  - CIFAR-10 linear probe accuracy (linear evaluation protocol). alt: CIFAR-Treffer, cifar_probe_h. [SimCLR]
- excess kurtosis: viertes Moment minus 3. uniform -1.2, Gaussian 0, Laplace +3; kleiner 0 = sub-Gaussian, größer 0 = super-Gaussian. alt: Form der Schublade. [Hyvärinen 2000]
- identifiability: Faktoren sind höchstens bis auf Reihenfolge und Transformation je Dimension wiederzufinden. [iVAE; Hyvärinen 2000]

## Statistik
- exact permutation test (zweiseitig), p. minimum attainable p: 2 gegen 2: 0.33, 3 gegen 3: 0.10, 5 gegen 5: 0.008.
- preregistration (PREREG), manipulation check, ablation, control condition.

## Code-Namen übersetzen
- Lauf 4 bis 16: delta_* = transformation-conditioned predictor + Prior *; delta_matched = mixed prior; delta_uniform = uniform prior; delta_gauss = Gaussian prior; delta_all_laplace = Laplace prior; delta_only = no prior. formbar (Lauf 17) = pos_y Laplace-verteilt.
- Lauf 18 (unconditioned predictor), Design factors x prior:
  - A_gleich = uniform factors + uniform prior (matched)
  - A_passend = uniform factors + mixed prior (mismatched)
  - B_passend = Laplace factors + mixed prior (matched)
  - B_gleich = Laplace factors + uniform prior (mismatched)
  - B_keine = Laplace factors + no prior
  Matching-Hypothese: Wechselwirkung (matched besser). Mischungs-Hypothese: mixed prior in beiden Welten besser.

## Nicht mehr verwenden
Schublade, Zielform, Welt, Sortierung, Bewegungs-Hinweis, Sprosse, Kontrollarm, Adresse/addr/address_hits, dep/Falten, formbar, passend/gleich/flach/spitz/gemischt.

## Quellen (DOI)
- SimCLR: Chen et al. 2020, 10.48550/arXiv.2002.05709
- LeJEPA: Balestriero, LeCun 2025, 10.48550/arXiv.2511.08544
- iVAE (MCC): Khemakhem et al. 2020, 10.48550/arXiv.1907.04809
- Locatello et al. 2019, 10.48550/arXiv.1811.12359; Locatello et al. 2020, 10.48550/arXiv.2002.02886
- FactorVAE: Kim, Mnih 2018, 10.48550/arXiv.1802.05983
- Zimmermann et al. 2021, 10.48550/arXiv.2102.08850
- SIE: Garrido et al. 2023, 10.48550/arXiv.2302.10283
- V-JEPA 2: Assran et al. 2025, 10.48550/arXiv.2506.09985
- Probes: Alain, Bengio 2016, 10.48550/arXiv.1610.01644
- Dimensional collapse: Jing et al. 2022, 10.48550/arXiv.2110.09348
- Extended Infomax: Lee, Girolami, Sejnowski 1999, 10.1162/089976699300016719
- ICA: Hyvärinen, Oja 2000, 10.1016/S0893-6080(00)00026-5

# PREREG Teil A Zeilen-Chirurgie (ERGAENZUNG3_AUTOR_ZEILEN_CHIRURGIE.md, 19:58)
Eval-only, CPU, read-only ckpt-Zugriff, kein Training. ckpt: v9_10k delta_matched s0 (mixed).

1. v = pos_y-Leserichtung in h (OLS pos_y ~ h, normiert).
2. Antwort der 5 fac_head-Zeilen W auf v (erwartet ~0 unter der Regel, bes. pos-Zeile idx 2).
3. Konstruierte Zeile w_new = OLS(pos_y ~ h) angehängt: z_ext = [z, h @ w_new]. KEIN Training.
4. Entscheidend: lin_r2 der angehaengten Zeile mit pos_y auf h-Sonden-Niveau (~0.5)?
   JA -> alles fuer pos noetige ist in h, nur Zeilenauswahl blockiert (H2-Direktbeweis).
   NEIN -> pos in h schwaecher/anders strukturiert als Sonden suggerieren; h-Befund relativieren.
Nullmodelle: zufaellige Gauss-Zeile, geschuffelte W-Zeilen (devil4).

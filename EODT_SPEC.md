# EoDT — Specifica di implementazione

> **Stato:** aggiornata il 04/11/2026 con tutte le decisioni prese. Le voci **[DA CONFERMARE]** hanno un default scelto ma non ancora confermato; le voci **[DA DECIDERE]** non hanno ancora una scelta. L'agente non cambia né le une né le altre di propria iniziativa. Tutto ciò che varia tra gli esperimenti si imposta da file di configurazione (§3.7).

## 0. Riepilogo delle decisioni

| Tema | Decisione | Stato | Dove |
|---|---|---|---|
| Backbone | DINOv2 con la classe di RF-DETR, la stessa delle baseline (fino al 10/12/2026 timm, come EoMT), attention globale, patch 16 al caricamento | deciso | §3.1 |
| Registri | DINOv2 con 4 registri, in EoDT e nella baseline | deciso (Niccolò) | §3.1 |
| Risoluzione | 576 px (come la Medium), uguale per tutte le taglie, configurabile | deciso | §3.1 |
| Projector | rimosso | deciso | §1 |
| Decoder | rimosso: query negli ultimi L2 blocchi del ViT | deciso | §3.2, §3.4 |
| L2 | 3 per ViT-S e ViT-B, 4 per ViT-L (come EoMT); **obbligatorio in ogni YAML**, nessun default nel codice | deciso, da ablare | §3.2 |
| Query | due modalità, scelte da configurazione. **Modello principale: `selection`** (stesso tipo di query della baseline RF-DETR, così l'ultimo anello della catena isola il solo decoder). **`learned` (come EoMT) è un'ablazione** | deciso | §3.3 |
| Numero di query | Q = 300, configurabile | deciso | §3.3 |
| Box | `learned`: box assoluto, ultimo strato e sigmoid in fp32 fuori dall'autocast; `selection`: Δ sempre rispetto al riferimento (b0 + offset `refpoint_embed`) | deciso | §3.5 |
| Testa | una sola, condivisa da tutti i blocchi L2; prima della testa la norm finale pre-addestrata del ViT (`vit.layernorm`), come EoMT | deciso | §3.5 |
| Allineamento a RF-DETR (audit del 07/12/2026) | quattro correzioni, ognuna in un commit: classe DINOv2 di RF-DETR e ordine di positional embedding e registri (D5/D6, 33a3b16e); xavier su `enc_output` e `ref_point_head` (D2, a435ac36); box di `learned` in fp32 (D7, ad16dd91); `query_pos` in ogni blocco L2 sugli ingressi di Q e K delle query (D1, aa9d105d). I checkpoint vecchi si convertono con `scripts/eodt/convert_checkpoint.py`; quelli `selection` addestrati prima di D1 si rivalutano al commit **ad16dd91**. Overfit ripetuto dopo le quattro correzioni: PASS (§9 passi 5 e 9) | deciso | §3.1, §3.3, §3.4, §3.5 |
| Group-DETR | due alternative a confronto: (a) niente gruppi, che è anche la prima versione; (b) gruppi con patch isolati | deciso (Niccolò) | §4 |
| Baseline | RF-DETR senza Group-DETR, configurazione Medium sul ViT-S (576 px, 4 layer di decoder, 300 query); decoder scritto nel YAML | deciso | §5 |
| Catena di ablazione | con finestre → senza finestre → senza projector → EoDT, tutte riaddestrate | deciso (Niccolò) | §5 |
| Scaling a ViT-B e ViT-L | baseline su ViT-L con il decoder di una configurazione RF-DETR su DINOv2-B "as is" (2XL: 5 layer, oppure Max: 6 layer; Tabella 7 del paper), patch 16 (Niccolò, 06/11/2026). Eventuale variante più grande "mimando le differenze tra i decoder S e B". **Deciso il 14/11/2026** (Niccolò: "fai girare queste GPU, non chiedermi il permesso per le run"; da discutere alla riunione del 19/11): ricetta lrcd1 per tutti (§9 riga 11), 12 epoch, un seed; ViT-L a **576 px**, patch 16, 4 registri, per EoDT-L e per le baseline L (stesso input del ViT-S: lo scaling cambia solo il backbone, come in EoMT, ed evita il limite della query selection a griglia ≥ 50, §3.3); EoDT-L `selection` con $L_2$ = 4; **due baseline L**: decoder della Max (6 layer, 1 finestra) e decoder della 2XL (5 layer, 2 finestre), il resto del decoder come §6 (hidden 512, teste 16/32, 4 punti, P4); `out_feature_indexes` [6, 12, 18, 24], cioè quelli della Max scalati sui 24 blocchi del ViT-L (scelta nostra, da dichiarare). Con 1 finestra (decoder della Max) tutti i 24 blocchi sono globali. Con 2 finestre (decoder della 2XL) sono globali solo i blocchi 6, 12 e 18 (base 0), cioè 3 su 24 contro 3 su 12 della Medium: la quota di attention globale si dimezza, e va dichiarato (agente, 14/11); LLRD invariato; memoria da verificare con i job di prova. ViT-B: solo latenza, con una baseline B con il decoder della 2XL nel benchmark (dalla fase 1 si addestra anche ViT-B: run 5, 6 e 7, §9.1). Gli anelli della catena restano fermi fino al 19/11. **Esito (18/11/2026, 12 epoch, lrcd1, EMA, mAP / AP50 / AP75):** EoDT-L 50,4 / 73,9 / 54,5 (job 64480253, 4:52 h); baseline L decoder Max 55,5 / 74,9 / 59,8 (64480271, 6:31 h); baseline L decoder 2XL 54,0 / 73,4 / 58,1 (64480279, 6:04 h); upper bound 2XL (DINOv2-B, 880 px, patch 20) 51,2 / 70,3 / 55,3 (64476546, 4:16 h); EoDT-S `learned` 24,9 / 39,3 / 26,1 (64479269). **Il divario si riduce con la taglia:** da 9,5 (ViT-S) a 5,1 (decoder Max) e 3,6 (decoder 2XL); in AP50 quasi chiuso (1,0 e −0,5, cioè EoDT-L sopra la baseline 2XL), resta in AP75 (5,3 e 3,6): sempre localizzazione. Latenza: EoDT-L 10,88 ms contro 13,34 (Max) e 12,33 (2XL). L'upper bound 2XL (8,9 ms) è più veloce di EoDT-L e un po' più accurato (+0,8), con ViT-B a 880 px. Upper bound Max: job 64476548 fallito per guasto del nodo lrdn3075 (errore CUDA all'avvio), rilanciato come 64738907. **Upper bound Max finito (21/11, job 64738907, 7:30 h): 53,4 / 72,0 / 57,8** (mAP / AP50 / AP75), latenza 15,11 ms, 868 GMAC: sopra la 2XL (51,2) ma sotto le baseline L a 576 px (54,0-55,5), che sono anche più veloci (12,3-13,3 ms). Contro EoDT-L: AP50 più basso (72,0 contro 73,9), AP75 più alto (57,8 contro 54,5), lo stesso schema della 2XL. Per dimensione: APs 28,3 (il più alto di tutti: la risoluzione aiuta i piccoli; EoDT-L 22,7, baseline L 24,9-26,9), APm 51,6, APl 70,2 (come EoDT-L). mAP per epoch: 36,6 / 40,4 / 43,1 / 44,8 / 46,8 / 48,5 / 50,0 / 51,3 / 52,3 / 53,2 / 53,4 / 53,4: sale fino all'epoch 10-11, come la 2XL è tra le più lente a convergere. **Analisi (metrics.csv scaricati in `TESI/runs_leonardo`):** divario per epoch contro il decoder 2XL 5,4 / 4,4 / 4,2 / 4,3 / 4,7 / 4,3 / 4,2 / 3,9 / 3,7 / 3,8 / 3,6 / 3,6, contro il decoder Max 8,4 → 5,1: cala soprattutto nella prima metà; nelle epoch 8-12 la pendenza è −0,05 (ViT-S), −0,06 (Max), −0,08 (2XL) punti per epoch, con oscillazioni di 0,06-0,09: discesa vera ma piccolissima, uguale per S e L. Il learning rate (cosine) nelle ultime 4 epoch è sotto il 20% del massimo, quindi da qui non si può dire se più epoch ridurrebbero il divario. Per dimensione (contro 2XL): small 2,2, medium 5,3, large 3,2 (a ViT-S 3,4 / 11,8 / 11,8). Loss finali di EoDT-L ancora più alte (contro 2XL: ce +6%, L1 +17%, GIoU +15%; a ViT-S +11/+27/+19%): stesso schema, attenuato. L'upper bound 2XL cresce ancora a fine training (49,3 → 51,2 nelle ultime 4 epoch). | deciso (provvisorio) | §3.6 |
| Ricetta di training | quella di RF-DETR con warm-up e learning rate che scende; rifinita sul ViT-S e identica per EoDT e baseline | deciso | §7 |
| Numero di epoch | 12 per le prime run, uguale per EoDT e baseline; definitivo dopo le curve | partenza | §7.1 |
| Warm-up | lineare di RF-DETR; quello in due fasi di EoMT come opzione, spenta di default | da rifinire | §7.1 |
| Batch totale | 16 (4 per GPU × 4 GPU), uguale per EoDT e baseline | partenza | §7.1 |
| Checkpoint riportato | proposta: modello finale con EMA; stessa regola per tutti | [DA DECIDERE] | §7.1 |
| NAS | no | deciso | §7 |
| Objects365 | no | deciso | §7 |
| Dataset | COCO 2017: train (118.287) per il training, val (5.000) per la valutazione | deciso | §6 |
| Configurazione | un file YAML per esperimento, letto da un loader in `eodt/` (non `rfdetr fit`); nessun valore scritto nel codice | deciso | §3.7 |
| Multi-scala | spento per EoDT e baseline (`multi_scale: off`): ingresso quadrato fisso | deciso | §7.1 |
| Git | l'agente non fa commit: li faccio io a mano | deciso | §2 |
| Logging | W&B offline sul nodo di calcolo, sincronizzato dal nodo di login; stessa run tra job ripresi | deciso | §7.3 |

## 1. Obiettivo

EoDT (Encoder-only Detection Transformer) applica l'approccio di **EoMT** alla detection di **RF-DETR**: niente projector e niente decoder. Le query di detection vengono concatenate ai patch negli **ultimi L2 blocchi del ViT**, e un'unica attention fa sia la self-attention tra query sia la cross-attention verso l'immagine.

Il confronto con la baseline deve essere **alla pari**: stesso codice di training, stesso dataloader, stessa valutazione, stessa ricetta. Per questo EoDT vive dentro il fork di RF-DETR e riusa tutto ciò che non riguarda l'architettura.

## 2. Repository e regole

| Cartella | Ruolo | Permessi |
|---|---|---|
| `rf-detr-eodt/` | fork di RF-DETR, branch `eodt` | si modifica **solo** qui |
| `ref-rfdetr/` | RF-DETR originale, **stesso commit** del fork | sola lettura |
| `ref-eomt/` | EoMT originale | sola lettura |

- Tutto il codice nuovo va in `src/rfdetr/models/eodt/`, con i test in `tests/eodt/`.
- **I file esistenti di RF-DETR non si modificano**, salvo il punto minimo necessario a registrare il nuovo modello, a farlo passare nel loop di training e a costruire la baseline (vedi §8). Ogni modifica fuori da `eodt/` va proposta nel piano e approvata prima di farla.
- Non si aggiorna il fork da `upstream/develop` durante la tesi.
- **L'agente non fa commit, push o altre operazioni git che modificano la storia** (`commit`, `push`, `rebase`, `reset`, `merge`). Alla fine di ogni passo si ferma e riassume cosa ha cambiato e quali test passano. Rivedo il diff e faccio il commit a mano.

## 3. Architettura

```
immagine ─► patch embed (patch 16) + pos. embed + [CLS, 4 registri]
         ─► blocchi L1 (solo token del ViT)
                │
                ├─► query (§3.3): selection ─► Q query con box b0
                │                 oppure learned (come EoMT) ─► Q query, senza b0
                ▼
         ─► [query ‖ token del ViT] ─► blocco L2 #1 ─► testa ─► b0 + Δ1   (aux loss)
                                    ─► blocco L2 #2 ─► testa ─► b0 + Δ2   (aux loss)
                                    ─► ...
                                    ─► blocco L2 #N ─► testa ─► b0 + ΔN   (uscita finale)
```

Lo schema mostra la modalità `selection`. Con la modalità `learned` le query non dipendono da L1, e la testa predice il box direttamente, senza b0 (§3.3, §3.5).

### 3.1 Backbone

- DINOv2 con la **classe di RF-DETR** (`WindowedDinov2WithRegistersBackbone` in `models/backbone/dinov2_with_windowed_attn.py`: Q, K e V con tre Linear separate, attention con SDPA), **la stessa delle baseline**, con attention globale (una finestra, nessun blocco a finestre). Le uscite del ViT di EoDT sono identiche bit per bit a quelle della baseline senza finestre (`test_baseline_backbone.py`).
- **Fino al 10/12/2026 era il ViT di timm**, come EoMT con DINOv2 (`ref-eomt/models/vit.py`): QKV in una sola Linear fusa. Stessi pesi e stesse uscite a meno di arrotondamenti fp32, ma velocità diversa: sul solo ViT a 576 px timm era più veloce del 10% su ViT-S e ViT-B e del 2% su ViT-L, quindi una parte del vantaggio di latenza di EoDT veniva dal codice e non dall'architettura. Corretto con l'audit del 07/12/2026 (D5, commit 33a3b16e): EoDT e baseline hanno lo stesso codice del ViT.
- Nome (`backbone_name`): `vit_small_patch14_reg4_dinov2` (ViT-S); `vit_base_patch14_reg4_dinov2` e `vit_large_patch14_reg4_dinov2` per le altre taglie. I nomi restano quelli di timm, ma identificano solo il checkpoint DINOv2 con registri (`DINOV2_SIZES` in `eodt/backbone.py`); un nome diverso dà errore.
- **Patch 16 al caricamento**: `load_pretrained_dinov2` (`eodt/dinov2_weights.py`), lo stesso caricamento delle baseline. Legge il checkpoint DINOv2 di Hugging Face a patch 14 e ricampiona il patch embedding (FlexiViT) e il positional embedding sulla griglia R/16 con le funzioni di timm (`resample_patch_embed`, `resample_abs_pos_embed`), come faceva `timm.create_model(..., patch_size=16)`. EoDT e baseline hanno gli stessi tensori con gli stessi nomi (`test_same_weights_as_eodt`); prima di D5 lo stesso test li confrontava, identici, con quelli di timm.
- **Ordine di positional embedding e registri** (D6): come RF-DETR, il positional embedding si somma a CLS e patch, poi i registri si inseriscono dopo CLS. timm lo sommava ai soli patch, con la posizione di CLS già sommata al token CLS: stesso risultato. L'embedding si calcola in `EoDTBackbone.embed` senza `interpolate_pos_encoding`, che è `@torch.compiler.disable` e romperebbe il grafo compilato; il positional embedding è già sulla griglia R/16.
- **Checkpoint addestrati con timm** (fino al commit 563efa0a): si convertono con `scripts/eodt/convert_checkpoint.py` (rinomina delle chiavi, QKV fusa divisa in tre, posizione di CLS a zero). Un checkpoint `learned` convertito dà le stesse uscite con il codice attuale. Un checkpoint `selection` convertito dà le uscite del training solo con il codice fino al commit **ad16dd91**: dal commit aa9d105d (D1, §3.3 punto 7) si carica senza errori ma calcola un'altra cosa. **Le run `selection` addestrate prima di D1 si rivalutano al commit ad16dd91.**
- **Registri: sì** (deciso con Niccolò). DINOv2 con 4 registri, sia in EoDT sia nella baseline.
- **Risoluzione R = 576** (deciso), la stessa della baseline (configurazione Medium di RF-DETR, §5). Uguale per tutte le taglie. Si imposta nel file di configurazione (§3.7), mai nel codice. Ingresso quadrato fisso, quindi niente padding: con R = 576 la griglia è 36×36 = 1296 patch.
- Normalizzazione dell'immagine: la fa già il dataloader di RF-DETR (media e deviazione standard di ImageNet). **Non va ripetuta nel modello**: la normalizzazione interna di EoMT non va copiata.

### 3.2 Divisione L1 / L2

- L2 = numero di blocchi finali che contengono le query. **Valori di partenza: 3 per ViT-S e ViT-B, 4 per ViT-L**, come in EoMT. È oggetto di ablazione, quindi è **obbligatorio in ogni file YAML**: nessun default nel codice né tabella per taglia. Se manca, la configurazione dà errore. I valori di partenza sono scritti nei YAML di partenza.
- L1 = blocchi totali − L2. Nei blocchi L1 entrano solo i token del ViT (CLS, registri e patch).

### 3.3 Query: due modalità

La costruzione delle query è **opzionale e si sceglie da configurazione** con `query_mode`. Entrambe le modalità devono restare disponibili, perché il confronto tra le due è un esperimento.

| `query_mode` | Query | Box | `enc_outputs` |
|---|---|---|---|
| `learned` (come EoMT) | `nn.Embedding(Q, D)`, uguali per ogni immagine | predetto direttamente dalla testa | assente |
| `selection` (come RF-DETR) | contenuto learnable; encoding del riferimento sugli ingressi di Q e K in ogni blocco L2 | riferimento + Δ | presente |

Q è configurabile, default 300 (EoMT ne usa 200). Nella modalità `selection`, Q è il numero di patch selezionati (top-Q).

**Modalità `learned` (come EoMT).** Come in `ref-eomt/models/eomt.py` (`self.q`, concatenato in `EoMT.forward`): Q vettori imparati, che non dipendono dall'immagine, attaccati ai token del ViT prima del primo blocco L2. Non c'è b0: la testa predice il box assoluto, `sigmoid(MLP(query))`, come in DETR.

**Modalità `selection` (come RF-DETR).** Riprende la selection a due stadi di RF-DETR (`ref-rfdetr/src/rfdetr/models/transformer.py`, `Transformer.forward`, ramo `if self.two_stage`), adattata a **una sola scala**: i patch in uscita da L1.

1. Prendi i soli token dei patch in uscita da L1 e applica `vit.layernorm`, come RF-DETR applica la norm finale di DINOv2 a ogni feature intermedia esportata (`apply_layernorm`). La norm vale solo per questo ramo: in L2 entrano i token grezzi di L1.
2. Genera le proposte con `gen_encoder_output_proposals` (stesso file), usando una sola scala e `unsigmoid=False` (perché `bbox_reparam=True`).
3. Applica `Linear` + `LayerNorm` (l'equivalente di `enc_output` / `enc_output_norm`), poi la testa di classe (`enc_out_class_embed`).
4. **Top-Q** in base al massimo punteggio di classe.
5. Solo sui token selezionati, la testa del box (`enc_out_bbox_embed`) predice un Δ rispetto alla proposta, con la stessa formula `bbox_reparam` di RF-DETR:
   - centro = Δxy · wh_proposta + xy_proposta;
   - dimensioni = exp(Δwh) · wh_proposta.

   Il risultato è il **box iniziale b0**, che viene staccato dal grafo (`detach`) come in RF-DETR. Il detach riguarda solo b0: la loss del primo stadio arriva anche ai blocchi L1, come in RF-DETR arriva al backbone.
6. Come in RF-DETR, a b0 si applica un **offset imparato** `refpoint_embed` (`nn.Embedding(Q, 4)`, a zero all'inizio, indicizzato per posizione nel top-Q) con la stessa formula `bbox_reparam`: il risultato è il **riferimento**. All'inizio il riferimento coincide con b0.
7. Il token di ogni query è il solo **contenuto learnable** (`nn.Embedding(Q, D)`, come `query_feat` di RF-DETR, che è il `tgt` del decoder). L'**encoding del riferimento** `query_pos` = `gen_sineembed_for_position(riferimento)` seguito da un MLP, come `ref_point_head` nel decoder di RF-DETR, si calcola **una volta** e si somma **in ogni blocco L2**, solo sui token delle query, **agli ingressi delle proiezioni Q e K**: mai a V né al flusso residuo. È quello che fa ogni layer del decoder di RF-DETR (`transformer.py`, `TransformerDecoderLayer.forward_post`): `q = k = tgt + query_pos` e `v = tgt` nella self-attention, `tgt + query_pos` come query della cross-attention deformabile, residuo su `tgt`; con `lite_refpoint_refine=True` `query_pos` si calcola una volta prima del ciclo dei layer. Nel blocco di DINOv2, che è pre-norm, l'ingresso delle proiezioni è `norm1(x)`: `query_pos` si somma **dopo `norm1`**, come in RF-DETR si somma a `tgt`, che esce già normalizzato dal layer precedente (decoder post-norm). Sommato prima di `norm1`, la LayerNorm lo mescolerebbe con il contenuto e ne cambierebbe la scala. Nessun MAC in più (le proiezioni Q e K leggono un tensore della stessa forma; MAC per componente identici, verificati su S, B e L), solo (L2 − 1)·Q·D somme in più; le condizioni della flash attention restano (`test_compile.py`). In ogni blocco L2 la testa predice Δ rispetto al riferimento (come `lite_refpoint_refine` di RF-DETR); i box non sono limitati a [0, 1], come in RF-DETR.

   **Fino al commit ad16dd91** contenuto ed encoding del riferimento si sommavano una volta sola, nel token della query all'ingresso di L2, e la posizione viaggiava poi nel flusso residuo, scelta fatta per non cambiare il calcolo dei blocchi pre-addestrati. Allineato a RF-DETR con l'audit del 07/12/2026 (D1, richiesto da Niccolò; commit aa9d105d): cambia il calcolo dei blocchi L2, non i loro parametri, quindi i checkpoint `selection` addestrati prima si rivalutano al commit ad16dd91 (§3.1). `learned` non ha riferimento né `query_pos`, e non cambia.
8. Le uscite di questo stadio (classi e box b0 prima del detach e senza offset) vanno in `enc_outputs`, per la loss del primo stadio: stesso `SetCriterion`, matching ungherese sulle Q proposte, pesi `_enc` uguali a quelli finali, come in RF-DETR.

**Limite di risoluzione per `selection`:** `gen_encoder_output_proposals` azzera le proposte con coordinate fuori da (0,01; 0,99). Con griglia ≥ 50 (≥ 800 px a patch 16) l'anello esterno di patch ha proposte nulle: se uno di quei patch viene selezionato, il suo box ha dimensione 0 e non riceve gradiente. RF-DETR ha lo stesso comportamento, quindi non si aggiunge un validatore (si manterrebbe la parità con la baseline); alle risoluzioni previste (576, 640, 704) non succede. La soglia dipende dalla griglia, non dai pixel. **Upper bound (11/11/2026):** la 2XL (griglia 44) non è toccata; la Max (griglia 69) sì, con 272 patch su 4.761 (5,7%, l'anello esterno) a proposta nulla. Non si corregge, perché l'upper bound resta l'architettura di RF-DETR "as is". Va dichiarato nella tesi.

**Inizializzazione dell'ultimo strato di `bbox_embed`:** dipende dalla modalità. In `learned` il box è assoluto: inizializzazione di default di `nn.Linear`, come DETR (con lo zero tutte le query partirebbero dallo stesso box). In `selection` il box è Δ rispetto al riferimento: **peso e bias a zero**, come RF-DETR, così all'inizio ogni query predice il proprio riferimento (cioè b0, perché `refpoint_embed` parte da zero). Il bias di `class_embed` parte da una probabilità a priori di 0,01 in entrambe le modalità, costante nel codice come in `LWDETR`.

**Inizializzazione di `enc_output` e `ref_point_head`** (solo `selection`): **xavier uniforme** sulle matrici dei pesi, bias e LayerNorm all'inizializzazione di default, come `Transformer._reset_parameters` di RF-DETR, il modulo che in RF-DETR contiene questi due moduli (le teste stanno fuori e hanno la loro inizializzazione, sopra). Si applica per ultima, così tutti gli altri parametri restano con l'inizializzazione di prima. Fino al 10/12/2026 i due moduli restavano all'inizializzazione di default di PyTorch, con valori da 1,7 a 2 volte più piccoli: errore del port, corretto con l'audit del 07/12/2026 (D2, commit a435ac36). `learned` non ha questi moduli e non cambia; i blocchi L2 sono pre-addestrati e non si toccano.

> **Ruolo delle due modalità:** `selection` è il **modello principale** di EoDT: la baseline RF-DETR usa la query selection, quindi solo con `selection` il confronto "baseline senza projector → EoDT" cambia il solo decoder. `learned` è un'**ablazione** nello stile di EoMT (query imparate, come Mask2Former ed EoMT): mostra se un detector encoder-only ha bisogno della query selection. Con `learned` la convergenza è più lenta (overfit del passo 5).
>
> **Ordine di implementazione:** prima `learned` (più semplice, usata per verificare il modello e l'infrastruttura: passi 1-6), poi `selection` (passo 9), prima del confronto con la baseline.

### 3.4 Blocchi L2

- Concatena **[query ‖ token del ViT]**, con le query in testa, come `ref-eomt/models/eomt.py`, `EoMT.forward`.
- Ogni blocco L2 è il **blocco originale di DINOv2**, con gli stessi pesi e la stessa struttura: attention, MLP e layer scale. **Nessun layer nuovo dentro i blocchi.**
- Con `selection` il blocco somma `query_pos` agli ingressi di Q e K delle query, dopo `norm1` (§3.3 punto 7, D1): cambia il calcolo, non i parametri. Con `learned` (nessun `query_pos`), e con `query_pos` nullo, il blocco è identico bit per bit al blocco DINOv2 di RF-DETR (`test_query_pos.py`). Nel codice è `L2Block`, sottoclasse del blocco di RF-DETR con il solo `forward` nuovo: i blocchi L2 già costruiti cambiano classe invece di essere ricostruiti, così nomi dei parametri, inizializzazione, generatore casuale e attribuzione dei MAC restano gli stessi. Fino al commit ad16dd91 i blocchi L2 erano i blocchi originali senza modifiche, con la posizione sommata una volta nel token della query.
- Attention: piena tra tutti i token nella versione base. L'attention mask serve solo per le varianti di Group-DETR (§4).
- Niente masked attention e niente mask annealing: sono specifici della segmentazione.

### 3.5 Testa e box

- **Una sola testa condivisa** da tutti i blocchi L2: `vit.layernorm` → classi (`Linear`) e box (MLP a 3 strati, come `bbox_embed` di RF-DETR).
- **La LayerNorm è la norm finale pre-addestrata del ViT** (`vit.layernorm` nella classe di RF-DETR, `vit.norm` in timm fino al 10/12/2026), applicata agli stati delle query dopo ogni blocco L2, come fa EoMT (`self.encoder.backbone.norm(x)` prima di `_predict`). Nessuna LayerNorm nuova: segue il principio della §3.4 (nessun layer nuovo dove il ViT ne ha già uno). Una LayerNorm dedicata alla testa resta un'eventuale ablazione.
- Si applica **dopo ogni blocco L2**, sui soli token delle query.
- Box, a seconda di `query_mode`:
  - `learned`: box assoluto, `sigmoid(bbox_embed(query))`, in ogni blocco L2. **L'ultimo strato di `bbox_embed` e la sigmoid si calcolano in fp32, fuori dall'autocast** (gli strati precedenti restano sotto autocast). In bf16 la sigmoid tra 0,5 e 1 rappresenta solo valori distanti 1/256, quindi i bordi del box finivano su una griglia di circa 2,5 px a 640 px; la sola sigmoid in fp32 non basta, perché il Linear in bf16 lascerebbe una griglia intorno a 1 px. Misura dell'audit del 07/12/2026: lo stesso checkpoint di EoDT-L `learned` rivalutato in fp32 passa da 46,9 a 47,9 AP (AP75 +1,7, small +1,3, AP50 +0,5), mentre EoDT-L `selection` non cambia (50,8 e 50,7). Corretto con D7 (commit ad16dd91); in fp32 (overfit in locale) non cambia nulla;
  - `selection`: **Δ sempre rispetto al riferimento** (b0 + offset `refpoint_embed`, §3.3), non al box del blocco precedente. È il comportamento di RF-DETR con `lite_refpoint_refine=True` e `bbox_reparam=True` (vedi `LWDETR.forward` in `ref-rfdetr/src/rfdetr/models/lwdetr.py`). Il riferimento è in fp32, quindi il box resta in fp32 come in RF-DETR.
- Uscita in formato RF-DETR, così `SetCriterion` e `PostProcess` funzionano senza modifiche:

```python
{
    "pred_logits": Tensor[B, Q, C],   # ultimo blocco L2
    "pred_boxes":  Tensor[B, Q, 4],   # cxcywh normalizzati in [0, 1]
    "aux_outputs": [{"pred_logits": ..., "pred_boxes": ...}, ...],  # gli altri blocchi L2
    "enc_outputs": {"pred_logits": ..., "pred_boxes": ...},         # solo con query_mode = "selection"
}
```

### 3.6 Scaling da ViT-S a ViT-B e ViT-L

**[DA DECIDERE]** Come scalare la baseline (decoder uguale per tutte le taglie oppure scalato come in RF-DETR) non è ancora deciso. Per EoDT lo scaling è chiaro: cambia il backbone e, al massimo, L2.

**Il codice deve permettere di passare da una taglia all'altra cambiando solo la configurazione, senza toccare il codice.** Devono quindi essere parametri di configurazione, senza valori scritti nel codice:
- **EoDT:** nome del checkpoint DINOv2 (`backbone_name`, §3.1), L2, risoluzione, numero di query; la dimensione nascosta si ricava dal backbone;
- **baseline:** taglia del backbone DINOv2, layer del decoder, dimensione nascosta (`hidden_dim`), teste di attention, numero di finestre, projector sì/no, risoluzione.

Il test del passo 1 e quello del passo 4 (§9) vanno ripetuti anche con ViT-B e ViT-L, almeno in forward e backward, senza training.

### 3.7 Configurazione ed esperimenti

**Regola generale:** ogni valore che può cambiare tra un esperimento e l'altro è un parametro di configurazione, mai un valore scritto nel codice. Ogni esperimento corrisponde a un file di configurazione, così da poter tenere traccia di cosa è stato lanciato.

- **Formato:** lo stesso dei YAML di RF-DETR in `configs/` (`model_config` e `train_config` con `class_path` e `init_args`), con `EoDTConfig` come `ModelConfig` (§8 punto 2).
- **Lettura:** un loader in `src/rfdetr/models/eodt/` (pyyaml), **non** il comando `rfdetr fit`. Motivo: `rfdetr fit` (`LightningCLI`) richiede `jsonargparse`, non installato, e soprattutto costruisce il `Trainer` senza passare da `build_trainer`, quindi epoch, gradient clipping, precisione, EMA, valutazione COCO e checkpoint di `TrainConfig` non verrebbero applicati. Il training usa `build_trainer` + `RFDETRModelModule` + `RFDETRDataModule`, come `RFDETR.train()`. Lo stesso loader vale per la baseline.
- **Dove:** `configs/eodt/` per EoDT e `configs/baseline/` per la baseline, un file per esperimento, con un nome che dica cosa cambia (per esempio `eodt_vits_576_l2-3_learned.yaml`, `baseline_medium_nowin.yaml`).
- **Parametri da esporre almeno:**
  - **modello EoDT:** backbone (che determina anche i registri: `…_reg4_dinov2` = 4 registri, nessun parametro separato), risoluzione, L2, numero di query, `query_mode` (`learned` / `selection`), numero di gruppi (`group_detr`: 1 = alternativa (a), > 1 = alternativa (b));
  - **baseline:** tutti quelli della §3.6;
  - **training:** epoch, batch, learning rate (testa e backbone), decadimento per strati, weight decay, warm-up (§7), EMA, `cls_loss_coef`, seed.
  - **non esposti:** i coefficienti di box (5) e GIoU (2) e i costi del matcher (2, 5, 2) restano fissi ai valori di RF-DETR (`ModelDefaults`), identici per EoDT e baseline (§7.1). Si espongono solo se la rifinitura della §7.2 lo richiede, con un test di equivalenza con `ref-rfdetr`.
- **Tracciabilità:** ogni run salva nella propria cartella di output una copia della configurazione completa usata, compresi i default. Senza `LightningCLI` non c'è un salvataggio automatico: lo fa il codice di training (passo 6). Nella stessa cartella vanno salvati anche il commit git del codice e le versioni di Python, PyTorch, CUDA e timm.
- **Default:** i valori di §3, §5 e §7 sono i default delle configurazioni. Un esperimento li cambia solo nel proprio file YAML.
- **Test:** per ogni parametro esposto, verificare che un valore diverso nel YAML arrivi davvero al modello (per esempio: con risoluzione 640 la griglia diventa 40×40; con L2 = 4 le query entrano un blocco prima).

## 4. Group-DETR

Le alternative da confrontare sono due, scelte con `group_detr` nel file di configurazione:
- **(a) niente gruppi** (`group_detr = 1`): Q query, nessuna duplicazione. È anche **la prima versione** da implementare, con entrambe le modalità di query, e non richiede codice in più.
- **(b) patch isolati** (`group_detr = G > 1`), da implementare **dopo** che la modalità `selection` funziona: G gruppi da Q query. Con l'attention mask:
    - le query di un gruppo vedono solo le proprie query e i patch;
    - i patch non vedono le query.

  Così i gruppi non si contaminano passando dai patch. Ogni gruppo ha le proprie query (con `selection`, la propria query selection, come in RF-DETR). Deve funzionare con entrambe le modalità. In valutazione si usa solo il primo gruppo.
- Scartata: duplicare i patch per ogni gruppo, perché troppo costosa.

## 5. Baseline

La baseline è **RF-DETR riaddestrato con lo stesso training di EoDT**, senza Group-DETR (deciso con Niccolò, per contenere il costo). Si toglie un componente alla volta fino ad arrivare a EoDT, come nella Tabella 1 di EoMT:

| Run | Finestre | Projector | Decoder |
|---|---|---|---|
| RF-DETR | sì (2) | sì | sì |
| senza finestre | no | sì | sì |
| senza projector | no | no: il decoder legge l'uscita dell'ultimo blocco del ViT, portata a `hidden_dim` con `Linear` + `LayerNorm` | sì |
| **EoDT** | no | no | no: query negli ultimi L2 blocchi |

- **Tutte le run vanno riaddestrate**, compresa quella con le finestre: i training devono essere equivalenti (Niccolò).
- **Configurazione:** **Medium di RF-DETR** sul ViT-S (deciso al passo 7): 576 px, 4 layer del decoder, 300 query. Niccolò ha indicato di partire da una configurazione di default di RF-DETR. Tutti i parametri del decoder (layer, dimensione nascosta, teste, punti) sono scritti esplicitamente nei YAML della baseline, così un cambio futuro (per esempio lo scaling a ViT-B e ViT-L, §3.6) richiede solo il YAML. `dim_feedforward` resta 2048, fisso come in tutte le taglie di RF-DETR.
- **Senza projector:** il decoder legge **solo l'uscita dell'ultimo blocco** del ViT (`out_feature_indexes: [12]` per ViT-S), portata a `hidden_dim` con **`Linear` + `LayerNorm`**: si tolgono insieme la fusione dei 4 blocchi e il projector, cioè proprio ciò che EoDT elimina. La `LayerNorm` resta perché il `MultiScaleProjector` di RF-DETR termina con una LayerNorm: senza, l'anello toglierebbe anche la normalizzazione dell'ingresso del decoder, e non si saprebbe quale delle due cose ha pesato. Così misura solo il contributo della fusione multi-scala. È la proiezione minima standard nei modelli tipo DETR.
- In comune con EoDT: DINOv2 con 4 registri, patch 16 (§8 punto 4), risoluzione, `group_detr = 1`, niente NAS, niente Objects365, stessa ricetta e stesse epoch (§7).
- **Latenza dell'RF-DETR originale:** si misura anche sui checkpoint pubblicati, senza riaddestrare (§6). Serve perché senza finestre la baseline è più lenta dell'originale, e confrontarsi solo con lei favorirebbe EoDT.

**Controllo fuori dalla catena: registri × Group DETR (fase 1, §9.1).** Gli anelli della catena restano senza Group DETR: `BaselineConfig` accetta solo `group_detr: 1`. Per misurare l'effetto di Group DETR da solo ci sono quattro run sulla Medium, una per combinazione:

| | 1 gruppo | 13 gruppi (default di RF-DETR) |
|---|---|---|
| **con 4 registri** | `baseline_medium_win_lrcd1.yaml`, `BaselineConfig` (già addestrata, §6) | `baseline_medium_win_gd13_lrcd1.yaml`, `GroupDetrBaselineConfig` (run 8) |
| **senza registri** | `rfdetr_medium_gd1.yaml`, `PublishedMediumConfig` (run 9) | `rfdetr_medium_gd13.yaml`, `PublishedMediumConfig` (già addestrata) |

- **Un solo fattore per volta:** i quattro YAML hanno gli stessi valori tranne `encoder` (registri), `group_detr`, `output_dir` e `run` (`tests/eodt/test_phase1_yaml.py`). Lungo una riga cambia solo Group DETR, lungo una colonna solo i registri. Le due run già fatte sono ai vertici opposti: tra loro cambiano entrambi i fattori, quindi da sole non bastano.
- **Classi** (`eodt/baseline.py`): `GroupDetrBaselineConfig` è una sottoclasse di `BaselineConfig` (DINOv2 con registri) in cui `group_detr` è un intero da scrivere nello YAML, senza default; così `BaselineConfig` resta vincolata a un gruppo. `PublishedMediumConfig` è la Medium come pubblicata (DINOv2-S senza registri), anch'essa con `group_detr` da scrivere. I modelli si costruiscono tutti con lo stesso codice (`build_model` e `adapt_baseline`).
- **Cosa fa Group DETR:** in training ci sono 13 gruppi da 300 query e 13 copie del primo stadio; nella self-attention del decoder i gruppi non si vedono, e il matching si fa per gruppo. In valutazione e in inferenza si usa solo il primo gruppo, quindi la latenza è quella dello stesso modello con un gruppo e non si rimisura.
- **Da dichiarare:** "con o senza registri" non sono solo 4 token. I pesi di partenza sono due checkpoint diversi, `facebook/dinov2-with-registers-small` e `facebook/dinov2-small`.

## 6. Valutazione

- **Accuratezza:** AP COCO sul validation set 2017 (5.000 immagini), con la valutazione di RF-DETR con `eval_max_dets: 100` (COCO standard; default di RF-DETR 500) e `num_select: 300` (come RF-DETR e la famiglia DINO). Nota: in COCOeval `maxDets` vale **per coppia (immagine, classe)**, quindi con `num_select: 300` si valutano fino a 300 detection per immagine. È la stessa convenzione con cui RF-DETR e DINO riportano i loro numeri, quindi si mantiene per la confrontabilità con i paper. Uguale per EoDT e baseline. Prima del confronto con la Tabella 5 di RF-DETR (§7.2) va verificato con quale valore sono calcolati i numeri del paper. Il test set non si usa (non ha etichette pubbliche). Per COCO, anche la fase `test` di RF-DETR ricade su val2017. Quale checkpoint si valuta è indicato in §7.1.
- **AP per dimensione (small/medium/large):** registrate da RF-DETR dal passo 6a. **Attenzione:** RF-DETR non passa alla metrica le `area` delle annotazioni COCO (`_convert_targets` in `training/callbacks/coco_eval.py`), quindi la dimensione di un oggetto si calcola dall'area del box, non da quella della segmentazione come nel COCO ufficiale. Le AP per dimensione sono confrontabili tra EoDT e baseline, ma **non con quelle dei paper**. [DA DECIDERE] se correggerlo prima di confrontarsi con i paper. La mAP 50:95 complessiva non è toccata dalle aree. **Crowd (29/11/2026):** il dataset di RF-DETR (`ConvertCoco`) scarta anche le annotazioni `iscrowd` (446 in val2017), quindi una detection su una zona crowd conta come falso positivo, mentre la valutazione COCO ufficiale la ignora: questo tocca anche la mAP 50:95 complessiva, allo stesso modo per EoDT e baseline. **Controllo del 29/11/2026 (job 65532184, `configs/eval/rfdetr_medium_val2017.yaml`, commit 6b9341c9):** stesse predizioni valutate con il nostro protocollo e con `CocoEvaluator` ufficiale (maxDets 100 e 500). RF-DETR Medium pubblicato (pesi senza EMA): nostro 54,3 / ufficiale 54,7 (maxDets 500: 54,8), uguale in bf16 e fp32: **riproduce il 54,7 del paper, quindi valutazione e costruzione del modello sono corrette**. Baseline `baseline_medium_win_lrcd1` (`last_ema.pth`): nostro 45,4 (la run è riprodotta esattamente) / ufficiale 45,9. Il protocollo vale circa +0,4/+0,5 mAP; maxDets 500 e fp32 non cambiano nulla. Le AP per dimensione invece cambiano molto (Medium pubblicato: small 27,7 contro 35,9, medium 52,3 contro 59,9; baseline: 16,2 contro 23,1, 42,2 contro 50,2): le conclusioni per dimensione vanno ricontrollate con il protocollo ufficiale. **Il divario della baseline dal paper (circa 8,8 punti in protocollo ufficiale) viene dal training** (Objects365, epoch, Group DETR, multi-scala), non dalla valutazione.
- **Rivalutazione ufficiale delle run principali (01/12/2026, commit c78c2f5e, job 65801918, 65801929, 65801967, `configs/eval/runs_*.yaml`):** `last_ema.pth` di ogni run, bf16, `CocoEvaluator` con maxDets 100. Controllo dei pesi: "ours" ridà il `val/mAP_50_95` dell'ultima epoch del `metrics.csv` al quarto decimale per 8 run su 9; per `baseline_vitl_576_maxdec_lrcd1` 0,5545 contro 0,5548 (0,03 punti: differenza numerica tra la valutazione del training su 4 GPU e questa su 1, causa non indagata; non può essere un checkpoint sbagliato). **Da qui in avanti i numeri riportati sono quelli ufficiali.** Ufficiale (tra parentesi il nostro protocollo):

  | Run | mAP | AP50 | AP75 | APs | APm | APl |
  |---|---|---|---|---|---|---|
  | EoDT-S `selection` lrcd1 | 36,3 (35,9) | 59,0 | 37,7 | 17,0 | 37,6 | 55,3 |
  | EoDT-S `selection` con lr decay² | 34,7 (34,4) | 57,6 | 35,7 | 16,2 | 35,6 | 53,2 |
  | EoDT-S `learned` lrcd1 | 25,1 (24,8) | 39,7 | 26,4 | 7,8 | 25,2 | 42,5 |
  | Baseline M lrcd1 | 45,9 (45,4) | 65,3 | 48,8 | 23,1 | 50,2 | 66,4 |
  | Baseline M con lr decay² | 45,9 (45,5) | 65,5 | 48,8 | 23,6 | 50,6 | 66,1 |
  | EoDT-L `selection` lrcd1 | 50,8 (50,4) | 74,6 | 54,9 | 29,6 | 54,9 | 72,5 |
  | Baseline L, decoder Max | 55,9 (55,5) | 75,5 | 60,2 | 35,3 | 61,9 | 76,4 |
  | Baseline L, decoder 2XL | 54,5 (54,0) | 74,1 | 58,5 | 33,1 | 60,2 | 74,6 |
  | Upper bound 2XL (880 px) | 51,7 (51,2) | 71,0 | 55,8 | 31,6 | 56,5 | 71,2 |
  | Upper bound Max (828 px) | 53,9 (53,4) | 72,8 | 58,3 | 35,6 | 58,0 | 71,2 |

  **Cosa cambia:** la mAP sale di 0,3-0,5 per tutti, quindi i divari in mAP restano gli stessi (EoDT-S contro baseline 9,6; EoDT-L contro decoder Max 5,1, contro decoder 2XL 3,7) e così AP50 contro AP75 (il divario resta nella localizzazione). Cambiano le AP per dimensione. Divario EoDT contro baseline, ufficiale (nostro): ViT-S small 6,1 (3,4), medium 12,6 (11,7), large 11,1 (11,8); ViT-L contro decoder Max small 5,7 (4,2), medium 7,0 (7,1), large 3,9 (4,6). In rapporto, EoDT-S arriva al 74% della baseline sui piccoli, 75% sui medi e 83% sui grandi; EoDT-L all'84%, 89% e 95%. **La conclusione "EoDT perde soprattutto sui medi" va corretta:** con le dimensioni ufficiali EoDT perde in modo simile su piccoli e medi, molto meno sui grandi. EoDT-L supera entrambi gli upper bound su AP50 e sui grandi (72,5 contro 71,2), mentre gli upper bound, a risoluzione più alta, sono avanti sui piccoli.
- **Velocità:** latenza (e FPS), **rimisurata da zero per tutti i modelli nelle stesse condizioni**, come fa EoMT (Appendice A.3): non si copiano i numeri dei paper, compresi quelli di RF-DETR (T4 + TensorRT), che quindi non sono confrontabili con i nostri. **Protocollo attuale**, con le impostazioni del compilatore di Niccolò (CUDA graph), script `scripts/eodt/benchmark.py`:

  | GPU | bf16 | fp16 | Job |
  |---|---|---|---|
  | A100 (Leonardo) | `configs/benchmark/a100_cudagraphs.yaml` | `configs/benchmark/a100_cudagraphs_fp16.yaml` | `scripts/leonardo/benchmark.sh` |
  | H200 (Legion) | `configs/benchmark/h200.yaml` | `configs/benchmark/h200_fp16.yaml` | `scripts/legion/benchmark.sh` |

  I quattro file differiscono solo in `amp_dtype` e `dataset_dir`. **Attenzione:** senza opzioni `scripts/leonardo/benchmark.sh` usa ancora il protocollo precedente (`a100.yaml`); quello attuale va chiesto con `PROTOCOL`, `PROTOCOL_FP16`, `EODT_VENV` ed `EODT_MODULES`, con il comando scritto nell'intestazione dello script.
  - **GPU:** A100 di Leonardo su nodo riservato (`--exclusive`); H200 di Legion (partizione `gpu_h200`) su un nodo condiviso con altri utenti, quindi con misure che possono essere più rumorose;
  - **ambiente separato da quello del training:** PyTorch **2.14.1** con CUDA 12.6 e torchvision 0.29.1 (`requirements-benchmark.txt`), con le altre versioni uguali a `requirements-eodt.txt` tranne ciò che PyTorch porta con sé (per esempio triton). Il training resta su PyTorch 2.6.0 (§11);
  - si misura il **forward di inferenza** (`export()`): dall'immagine già preprocessata e già sulla GPU a box e logit dell'ultimo blocco L2 o layer del decoder, senza teste intermedie né `enc_outputs` (il primo stadio di `selection` resta). Preprocessing, copia sulla GPU e post-processing esclusi (il post-processing è identico per tutti: 300 query, 91 classi);
  - **compilazione:** `torch.compile` con Inductor, modo default, `fullgraph=True` (un graph break è un errore) e **CUDA graph** (`triton.cudagraphs`); in più `combo_kernels`, controlli a runtime di dimensioni, allineamento e scalari spenti, `cudnn.benchmark` attivo e `torch.inference_mode`. Attention SDPA nel ViT di tutti i modelli, che ora usano la stessa classe DINOv2 (§3.1). Ogni record dice quante CUDA graph Inductor ha saltato (`cudagraph_skips`), e `benchmark.py compare` fallisce se sono più di zero;
  - **precisione:** ogni modello si misura in **bf16** (come in training) e in **fp16** (deciso il 03/12/2026), in due processi uno subito dopo l'altro, così le due misure sono vicine nel tempo. Se un modello non si compila o non supporta la precisione del protocollo, si misura senza e lo si registra, e `compare` fallisce;
  - batch 1. La prima chiamata (compilazione) è cronometrata a parte, poi **500** iterazioni di warm-up (in cui si registrano le CUDA graph), poi tutte le **5.000** immagini di val2017. Ogni forward tra due `torch.cuda.synchronize()`, cronometrato con `perf_counter`;
  - **si riporta solo la media**, con FPS = 1000 / media. Mediana, deviazione standard, p95 e la misura con gli eventi CUDA restano nei record come controllo. **Soglia sotto la quale una differenza di latenza non si presenta come risultato: 2% sulla A100, 8% sulla H200**, perché il nodo di Legion è condiviso. Misura del rumore: fra i job 2188888 e 2226082, sui 18 modelli con codice invariato, la latenza si sposta fino a circa l'8% (2XL: 3,743 → 3,472 ms) e 3 modelli superano il 5%. Misurare nello stesso job non basta a togliere il rumore: anche i rapporti fra modelli dello stesso job cambiano da un job all'altro, oltre il 5% per 25 coppie su 153 e oltre l'8% per 3. **Gli effetti piccoli (L2, numero di query) si leggono quindi sulla A100.** `benchmark.py compare` resta al 2% per entrambe (`MAX_LATENCY_DIFF`), quindi sulla H200 può fallire per il solo rumore;
  - **modelli: 24, ognuno in bf16 e in fp16 (48 record per job).** EoDT `selection` e `learned` su ViT-S, ViT-B (L2 = 3) e ViT-L (L2 = 4); la baseline su ViT-S (Medium) e su ViT-B e ViT-L con il decoder della 2XL, ognuna con finestre, senza finestre e senza projector; la baseline su ViT-L con il decoder della Max, che ha già una sola finestra, con e senza projector; i quattro checkpoint pubblicati; XL, 2XL e Max della Tabella 7. Si misurano senza pesi addestrati da noi, perché la latenza non dipende dai pesi;
  - **pubblicati e Tabella 7:** i checkpoint pubblicati sono **Nano, Small, Medium, Large**, costruiti con un solo gruppo di query (parametri usati in inferenza). I pubblicati non hanno registri (4 token su 1.296, effetto trascurabile, da dichiarare); le loro AP vengono dal paper con Objects365 e non sono confrontabili con le nostre run: nel grafico latenza-accuratezza vanno distinte. Le architetture XL, 2XL e Max della Tabella 7 di RF-DETR hanno DINOv2-B senza registri, pesi casuali e patch 20, 20 e 12. La tabella non riporta il decoder: `hidden_dim` 512, teste 16 e 32, 4 punti, blocchi [3, 6, 9, 12], P4 sono **ricavati** confrontando parametri e GFLOPs dell'Appendice E (scarti: parametri ≤ 0,03%, GFLOPs ≤ 0,8%; sulla Medium, calibrazione, 0,0% e 0,67%). **Per XL e 2XL è confermato (11/11/2026):** coincide campo per campo con le classi `RFDETRXLargeConfig` e `RFDETR2XLargeConfig` di `rfdetr_plus` (versioni 1.0.1 e 1.2.0, `models/detection.py`, lette con PyPI Inspector senza installare né scaricare nulla; lettura autorizzata da Niccolò il 10/11/2026, §10). Le uniche differenze sono volute: `group_detr` 1 (parametri d'inferenza), nessun checkpoint e `num_classes`. La config ufficiale ha 365 come default, ma i parametri della Tabella 7 (126,4 M e 126,9 M) tornano solo con 90 classi, quindi il benchmark resta con 91 logit per tutti i modelli. Questo conferma anche `dim_feedforward` 2048. **La Max resta un'inferenza:** non è in `rfdetr_plus`, che contiene solo XL, 2XL, Atto, Femto e Pico.
  - memoria: `max_memory_allocated` durante la misura, pesi compresi, e `max_memory_reserved`, che comprende anche il pool delle CUDA graph;
  - **MAC** (FLOPs / 2, convenzione fvcore/detectron2) con `FlopCounterMode` di PyTorch, su un'immagine in fp32 con il backend math di SDPA (su CPU l'attention fused non viene contata), totali e per componente. Non conta `grid_sample` (~0,003 GMAC sulla baseline), softmax (~0,5%, uguale per tutti), normalizzazioni ed elementwise;
  - con i risultati si salvano protocollo, nodo, GPU, versioni e commit.

  **Protocollo precedente** (`configs/benchmark/a100.yaml`): PyTorch 2.6.0, niente CUDA graph, `torch.no_grad`, solo bf16, solo A100. **Tutte le latenze scritte finora in questa specifica (§0 e §9, riga 13) vengono da lì** (job 64060701, 64060708 e 64479272), con EoDT ancora sul ViT di timm (§3.1): non si confrontano con quelle del protocollo attuale.
- **Script di benchmark:** uno solo, usato per EoDT, per la baseline e per i checkpoint pubblicati di RF-DETR (§9 passo 13). La latenza non dipende dai pesi addestrati: i numeri definitivi si misurano sui modelli finali.

## 7. Training

### 7.0 Impostazione

- **Una sola ricetta, identica per EoDT e baseline.** Si parte dalla ricetta di RF-DETR e la si rifinisce; la ricetta finale si usa per tutti i modelli.
- **Attenzione:** i default di `TrainConfig` sono pensati per il **fine-tuning** di un RF-DETR già addestrato (`pretrain_weights` = checkpoint pubblicato): learning rate costante, nessun warm-up, checkpoint migliore su val. Qui invece si parte da DINOv2 con parti nuove casuali (decoder nella baseline, query e teste in EoDT), come in EoMT. Per questo il punto di partenza ha **due sole correzioni**, entrambe già disponibili in RF-DETR:
  - un **warm-up** (`warmup_epochs`);
  - un **learning rate che scende verso la fine** (`lr_scheduler: "cosine"`), così il training finisce in un punto stabile.
- **Dataset:** COCO 2017, train (118.287 immagini); valutazione su val2017 (§6).
- **Multi-scala spento** per EoDT e baseline: `multi_scale: off` e `square_resize_div_64: true` in ogni YAML, e il builder di EoDT rifiuta valori diversi. Motivo: EoDT ha un ingresso quadrato fisso (pos embed per una sola griglia), come EoMT. È una differenza rispetto alla ricetta originale di RF-DETR (multi-scala per batch, per la Medium da 416 a 736 px), uguale per entrambi i modelli e da dichiarare nella tesi. Il multi-scala per entrambi resta una possibile rifinitura della §7.2: in EoDT servirebbe interpolare il positional embedding come la classe di RF-DETR (`interpolate_pos_encoding`, che `EoDTBackbone.embed` oggi non chiama, §3.1; fino al 10/12/2026 era `dynamic_img_size` di timm).
- **Augmentation:** pipeline di torchvision, fissata esplicitamente con `augmentation_backend: torchvision` in ogni YAML. Albumentations non è installato (§11); fissarlo evita che il comportamento cambi a seconda dei pacchetti presenti.
- **Niente NAS e niente Group-DETR** nella prima versione.
- **Niente pre-training su Objects365** (deciso): EoDT e baseline partono entrambi da DINOv2 e si addestrano solo su COCO.

### 7.1 Ricetta di partenza

| Iperparametro | RF-DETR (default) | EoMT | Partenza | Stato |
|---|---|---|---|---|
| Learning rate | 1e-4 | 1e-4 | 1e-4 | deciso |
| Learning rate del backbone | 1,5e-4 | 1e-4 | 1,5e-4 | deciso |
| Decadimento per strati | 0,8 | 0,8 | 0,8, con la formula sotto la tabella | deciso |
| Weight decay | 1e-4 | 0,05 | 1e-4 | deciso |
| Gradient clipping | 0,1 | 0,01 | 0,1 | deciso |
| Loss, matcher, augmentation | RF-DETR | — | RF-DETR | deciso |
| EMA | sì (0,993) | no | sì | deciso |
| Precisione | bf16 su A100 | fp16 | bf16 | deciso |
| Warm-up | nessuno | due fasi | lineare, `warmup_epochs: 1` (circa 7.400 iterazioni con batch 16) | partenza, da rifinire |
| Schedule del learning rate | costante (`step` con `lr_drop` = epoch) | polinomiale fino a 0 | `cosine` fino a ~0 | da rifinire |
| Epoch | 100 | 12 | **12**, fisse, uguali per tutti | partenza; il numero definitivo dopo le prime run |
| Batch totale | 4 per GPU (16 effettivo raccomandato) | 16 | **16**: `batch_size: 4` per GPU × 4 GPU, `grad_accum_steps: 1` | partenza |
| Seed | — | 0 | **0**, uguale per EoDT e baseline | deciso |
| Checkpoint riportato | migliore su val (`checkpoint_best_total.pth`) | finale | proposta: finale con EMA (`last_ema.pth`), migliore registrato solo come controllo | [DA DECIDERE] |

**Learning rate e weight decay del ViT: identici alla baseline**, tensore per tensore (formula di RF-DETR: `get_dinov2_lr_decay_rate`, `get_dinov2_weight_decay_rate`, `lr_component_decay`²):
- learning rate = `lr_encoder` · 0,8^(n + 1 − id) · 0,7², con n = profondità + 1 (13 per ViT-S e ViT-B, 25 per ViT-L) e id = 0 per gli embedding (patch, pos, CLS, registri), i + 1 per il blocco i, n + 1 per la norm finale. Quindi ultimo blocco ×0,8², embedding ×0,8¹⁴;
- **i blocchi L2 seguono la stessa formula degli altri blocchi**: sono blocchi pre-addestrati di DINOv2, non strati nuovi;
- weight decay 0 su embedding, bias e norm; `weight_decay` sugli altri pesi, layer scale compreso;
- moduli nuovi: learning rate `lr` = 1e-4, come query e teste di RF-DETR. Sono: query (`learned`) o `query_feat`, `refpoint_embed` e `ref_point_head` (`selection`), `class_embed`, `bbox_embed` e il primo stadio della selezione (`enc_output`, `enc_output_norm`, `enc_out_class_embed`, `enc_out_bbox_embed`). Unica differenza consapevole da RF-DETR: lì `ref_point_head` sta nel decoder e prende `lr` · 0,7 (`lr_component_decay`); in EoDT il decoder non c'è, e `ref_point_head` è un modulo nuovo come le query, quindi prende `lr`.

**Valori di partenza** (confronto con la baseline, passo 10): batch totale 16, 12 epoch, `warmup_epochs: 1`, seed 0. Non sono definitivi: si rifiniscono al passo 11 (§7.2). Note:
- la schedule `cosine` dipende dal numero di epoch: run con epoch diverse non sono confrontabili tra loro, solo EoDT e baseline alla stessa durata;
- il YAML con questi valori è quello per Leonardo (bf16, 4 GPU). Per l'overfit in locale (passo 5) c'è un YAML a parte (`eodt_vits_576_l2-3_learned_overfit.yaml`): stesso modello a **576 px** (memoria misurata sulla GTX 1650: 3,36 GB su 4), fp32, batch 4 (batch effettivo 4, perché con 20 immagini un batch più grande fa campionare con ripetizione), 120 epoch con 10 di warm-up (stessa forma della schedule), augmentation spenta (`aug_config: {}`, `scale_jitter: false`), valutazione di modello ed EMA. Se va in out of memory si riduce prima il batch, non la risoluzione.

Tutti i valori si impostano nei file YAML (§3.7). Il checkpoint riportato, qualunque sia, deve seguire la stessa regola per EoDT e baseline.

- **Warm-up in due fasi di EoMT** (prima solo le parti nuove, poi anche il backbone; `ref-eomt/training/two_stage_warmup_poly_schedule.py`): opzione da configurazione, **spenta di default**. Si prova solo se il warm-up lineare non basta. Se si usa, si usa anche nella baseline.

### 7.2 Rifinitura della ricetta

- **Si rifinisce solo sul ViT-S.** La ricetta trovata si porta su ViT-B e ViT-L senza nuove ricerche.
- **Pochi parametri, uno alla volta**, in quest'ordine:
  1. **stabilità** (warm-up, learning rate, gradient clipping), se la loss esplode o l'AP non sale;
  2. **durata** (epoch, schedule), guardando le curve di val.
- **Non sono rifiniture** le scelte di EoDT (L2, `query_mode`, Group-DETR): sono gli esperimenti della tesi e si fanno con la ricetta già fissata.
- **Parità con la baseline:** ogni modifica alla ricetta va provata anche sulla baseline. Se una modifica aiuta EoDT ma peggiora la baseline, si tiene una sola ricetta e lo si riporta.
- **Tracciabilità:** ogni tentativo è un file YAML e una run su W&B. Si tiene l'elenco delle configurazioni provate e del motivo della scelta finale.
- **Controllo che la baseline non sia indebolita:** l'idea iniziale era confrontare la baseline con finestre con un RF-DETR addestrato senza Objects365 (paper, Tabella 5). **Verificato il 06/11/2026 sul paper: non è possibile così.** La Tabella 5 parte da LW-DETR (M), già pre-addestrato su Objects365, e la riga "+ Additional O365 Pre-Training" ne aggiunge altro; la Tabella 6 dichiara che tutti i modelli sono pre-addestrati con 60 epoch di Objects365. Il paper quindi non riporta un RF-DETR addestrato solo su COCO. Riferimenti del paper: RF-DETR (M) 54,7 AP su COCO val (Tabella 2), con pre-training su Objects365, NAS e Group-DETR. Il confronto con la nostra baseline (45,5 AP, 12 epoch, solo COCO) non è alla pari e va presentato come tale; un controllo alternativo è da decidere con Niccolò (per esempio una run più lunga della baseline).

### 7.3 Logging su W&B da Leonardo

I nodi di calcolo di Leonardo non hanno accesso a internet: W&B lavora **offline** durante il job e i dati si caricano **dal nodo di login**.

- RF-DETR ha già il logger W&B (`TrainConfig`: `wandb`, `project`, `run`; `WandbLogger` in `training/trainer.py`). Va attivato da YAML, non scritto da capo.
- **Nello script SLURM:**
  - `WANDB_MODE=offline`;
  - `WANDB_DIR` su `$WORK` o `$SCRATCH`, non su `$HOME`, che ha poco spazio;
  - `WANDB_RUN_ID` fisso per esperimento e `WANDB_RESUME=allow`: un training che supera le 24 ore viene spezzato in più job, che devono continuare **la stessa run** su W&B invece di crearne una nuova per ogni job.
- **Entità:** `WANDB_ENTITY=tom100-politecnico-di-torino` in `scripts/leonardo/env.sh`, il team dell'organizzazione accademica `tom100-politecnico-di-torino-org` (piano Academic, gratuito, approvato il 05/11/2026). Va fissata esplicitamente: l'entità predefinita dell'account è un altro team, di un progetto d'esame. Niccolò si può invitare nel team.
- **Dal nodo di login:** `wandb sync <cartella della run offline>` alla fine di ogni job, oppure periodicamente durante il job per seguire le curve. Il login a W&B lo faccio io a mano, una volta sola.
- **Cosa registrare:** loss (totale e per componente), AP e AP50/AP75/APs/APm/APl a ogni valutazione, learning rate, tempo per iterazione e immagini al secondo, memoria GPU. Configurazione completa e commit git come in §3.7.
- **Non caricare su W&B i checkpoint**: sono pesanti e restano su `$WORK`.
- Con più GPU scrive su W&B solo il processo principale (rank 0). Lightning lo fa già: verificare che non ci siano run doppie.
- Test (passo 6): un job di prova di pochi minuti, poi sincronizzato dal nodo di login, deve comparire su W&B con configurazione e curve; un secondo job ripreso dal checkpoint deve continuare la stessa run.

## 8. Punti di integrazione da verificare (il piano li deve risolvere)

1. **Learning rate per strati:** `_build_param_dicts` (`training/param_groups.py`) presuppone `model.backbone` di tipo `Joiner` con `backbone[0].get_named_param_lr_pairs(...)`, e cerca i parametri del decoder con il nome `transformer.decoder`. Per EoDT serve il decadimento per strati sui blocchi del ViT, compresi i blocchi L2. **Proporre** la soluzione meno invasiva: una struttura compatibile oppure una funzione dedicata per i gruppi di parametri.
2. **Costruzione del modello:** come `build_model` / `build_model_from_config` (`models/lwdetr.py`) e la configurazione (`config.py`) arrivano a `RFDETRModelModule`. EoDT ha bisogno di una propria `ModelConfig` (`EoDTConfig`) e di un punto di registrazione.
3. **Ingresso:** `LWDETR.forward` riceve un `NestedTensor`. EoDT deve accettare lo stesso tipo e ignorare la maschera, perché l'ingresso è quadrato e senza padding (`square_resize_div_64`).
4. **Backbone della baseline:** RF-DETR carica DINOv2 da Hugging Face (`models/backbone/dinov2.py`). I registri sono già supportati (`use_registers`, encoder `dinov2_registers_windowed_small`). Però:
   - con `patch_size != 14` **i pesi pre-addestrati non vengono caricati**, perché la repo pubblica si aspetta un checkpoint RF-DETR già a patch 16. Serve una conversione 14→16 al caricamento (ricampionamento del patch embedding, come fa timm), altrimenti la baseline parte da pesi casuali;
   - `EncoderName` (`config.py`) prevede i registri solo per la taglia small. **Risolto al passo 8a senza toccare `config.py`:** `BaselineConfig` accetta `dinov2_registers_windowed_{small,base,large}`.
   - **la baseline con registri oggi non si costruisce** (verificato al passo 4b): con transformers 5.17, `encoder: dinov2_registers_windowed_small` dà `ValueError: out_features and out_indices should have the same length`, perché `dinov2_with_registers_small.json` contiene `out_indices` e `DinoV2.__init__` sovrascrive solo `out_features`. **Risolto al passo 8a** con una riga in `dinov2.py` (`dino_config.pop("out_indices", None)`), con test; i pesi a patch 16 si caricano dopo `build_model` (`eodt/dinov2_weights.py`) con le stesse funzioni di timm, e coincidono tensore per tensore e nelle feature con quelli di EoDT (S, B e L).
5. **Baseline senza projector:** RF-DETR non ha un'opzione per togliere il projector. Serve un'opzione da configurazione che lo sostituisca con `Linear` + `LayerNorm` sull'uscita dell'ultimo blocco del ViT (§5).

6. **Pesi delle aux loss:** `build_criterion_and_postprocessors` (`models/lwdetr.py`) costruisce i pesi delle loss intermedie con `range(args.dec_layers - 1)`. EoDT non ha decoder: servono **L2 − 1** pesi, uno per ogni blocco L2 tranne l'ultimo. Senza questa correzione le `aux_outputs` restano senza peso e la deep supervision sparisce **senza errori**. Va coperto da un test.
7. **Numero di classi:** `EoDT(num_classes=...)` è il numero di uscite. Come in `build_model`, il costruttore che legge la configurazione passa `num_classes + 1`: per COCO `ModelConfig.num_classes = 90` → **91 uscite** (gli id COCO 1-90 sono usati direttamente come indici; sigmoid per classe, nessuna classe "nessun oggetto").
8. **`query_mode` in `EoDTConfig`:** campo della configurazione già dal passo 4, per ora con il solo valore `learned`, così compare nei YAML delle prime run (passo 6). Il valore `selection` si aggiunge al passo 9.
9. **`C2f.forward` del projector con `torch.compile` (passo 13):** in `models/backbone/projector.py` la riga `y.extend(m(y[-1]) for m in self.m)` viene compilata da PyTorch 2.6 valutando il generatore prima dell'`extend`: i bottleneck ricevono tutti lo stesso ingresso invece di essere in catena, e il modello compilato dà uscite diverse dall'eager (fino a 0,97 sui box). Il training non è toccato (compile spento), ma il benchmark misurerebbe un'altra funzione. Correzione: ciclo `for` con `append`, uscita in eager identica bit per bit (il test di equivalenza con `ref-rfdetr` resta valido), compilato = eager; coperta da un test. Riguarda anche la baseline e i checkpoint pubblicati, quindi la latenza di RF-DETR si misura sul codice corretto. Possibile segnalazione a RF-DETR upstream.
10. **`gen_encoder_output_proposals` con `torch.compile` (passo 13):** in `models/transformer.py`, su GPU, Inductor di PyTorch 2.6 non compila la funzione (`TypeError: Expected a number but got Identity`), e i modelli con la query selection a due stadi ricadono su eager (8 su 9 nei job 63658277 e 63658304). La causa è un `torch.cat` che ne legge altri (`grid` e `scale` dentro `torch.cat((proposals_grid, wh), -1)`) insieme a `.all(-1)` su 4 elementi, che Inductor srotola con indici costanti lungo quella dimensione: con `unroll_reductions_threshold = 1` tutti i casi compilano (job di diagnosi del 08/11/2026). Correzione: ogni livello si costruisce con un solo `torch.stack` di cx, cy, w, h (variante `stack_xywh`, scelta con la regola fissata prima del job tra quelle provate con `scripts/leonardo/diagnose_compile.py`; compila in bf16 e fp32 su tutti i casi). Firma, maschere e `unsigmoid` invariati, uscita in eager identica bit per bit a `ref-rfdetr` (`tests/eodt/test_rfdetr_unchanged.py`: con e senza maschera, `unsigmoid`, uno e due livelli, batch 1 e 3, fp32 e bf16). Riguarda anche la baseline e i checkpoint pubblicati, quindi la latenza di RF-DETR si misura sul codice corretto. L'export ONNX non è verificato in locale (`onnx` non installato; export fuori dalla specifica, §10). Possibile segnalazione a RF-DETR upstream o a PyTorch.

Per i punti 4 e 5, proporre la soluzione meno invasiva.

## 9. Ordine di lavoro e verifiche

Ogni passo si chiude **solo** quando il suo test passa. Poi l'agente si ferma: rivedo il diff e faccio io il commit (§2) prima di passare al passo successivo.

**Principio dell'ordine:** su EoDT da solo si fanno i test, l'overfit e i job di prova di **verifica** su Leonardo (la run completa di verifica con `learned` è stata tolta il 05/11/2026, passo 6). La **rifinitura della ricetta** (§7.2) si fa solo dopo, guardando insieme EoDT e baseline, così la ricetta non viene tarata su un solo modello.

| # | Passo | Test di verifica |
|---|---|---|
| | **EoDT `learned`** | |
| 1 | Backbone timm a patch 16 (dal 10/12/2026 classe DINOv2 di RF-DETR, §3.1) | Nessuna chiave mancante o inattesa nel caricamento. Feature a patch 14 identiche al modello timm originale. Shape della griglia uguale a R/16. |
| 2 | Blocchi L2 con query | Shape corrette. **I token del ViT in uscita da L1 sono identici a quelli del ViT senza query.** Con 0 query, l'uscita è identica al ViT originale. |
| 3 | Query `learned` e testa | Formato dell'uscita come in §3.5, senza `enc_outputs`. Box in [0, 1]. |
| 4 | Collegamento a criterion, training e configurazione YAML | Forward e backward su 2 immagini. Loss finita. **Gradiente non nullo su tutti i parametri addestrabili.** Il modello si costruisce da un file in `configs/eodt/`. |
| 5 | **Overfit su 20 immagini** COCO, in locale | Dopo **2.400 step** (480 epoch, warm-up 40, valutazione ogni 4 epoch), sia per il modello sia per l'EMA: **AP50 ≥ 0,95** e **mAP 50:95 ≥ 0,85**; loss sempre finita; `loss_giou` dell'ultimo blocco ≤ 0,10. Soglie fissate prima del lancio. **Se non passa, ci si ferma e si fa debug: non si va avanti.** L'overfit si ripete poi su Leonardo (bf16, A100) come primo job del passo 6. **Esito (passo 5): PASS.** Con 600 step non bastava (mAP 0,795, convergenza lenta delle query `learned`; su 1 immagine mAP 1,0 dopo 215 step, nessun bug trovato); con 2.400 step: modello mAP 50:95 0,979 e AP50 0,988, EMA 0,977 e 0,988, `loss_giou` 0,013. **Ripetuto l'11/12/2026 dopo le quattro correzioni dell'audit (commit aa9d105d): PASS.** Per `learned` cambia solo il ViT (D5/D6): D2 e D1 riguardano solo `selection`, e D7 non agisce in fp32. Stesso YAML con `output_dir` e `run` nuovi (`output/eodt_vits_576_l2-3_learned_overfit_aa9d105d`): modello ed EMA mAP 50:95 0,976 e AP50 0,989, `loss_giou` 0,015; 65,6 min, picco 2,96 GB (prima 2,52, causa non indagata; resta nei 4 GB). Curve sovrapposte a quelle di prima: mAP 50:95 ≥ 0,85 all'epoch 360 per il modello e 288 per l'EMA (prima 356 e 268); `loss_ce` finale 0,260 contro 0,229. Differenze piccole, dello stesso ordine delle oscillazioni tra una valutazione e l'altra: con un solo seed non si separano da variazioni casuali. |
| 6 | Script per Leonardo e **verifica dell'infrastruttura** su COCO (ViT-S, ricetta di partenza §7.1). **Aggiornato il 05/11/2026:** la run completa con `learned` si salta. `learned` è un'ablazione da rifare comunque con la ricetta finale (passo 11), quindi una run di 12 epoch servirebbe solo come verifica, e per la verifica bastano, **per ciascuno dei due modelli del passo 10** (EoDT `selection` e `baseline_medium_win`), un overfit in bf16 su A100 e i job di prova (stop e ripresa). Dopo i job di prova si passa direttamente al passo 10. **Esito overfit in bf16 su A100 (05/11/2026): PASS per entrambi** (job 63612867 e 63612888, 1 GPU, venv su `$FAST`, pesi offline, W&B offline sincronizzato su `tom100-politecnico-di-torino/eodt`): EoDT `selection` mAP 50:95 0,9985 (modello ed EMA), AP50 1,000, `loss_giou` 0,0095, 7,3 min per 2.400 step, 2,23 GB; baseline con finestre mAP 1,000 e AP50 1,000, `loss_giou` 0,0042, 10,0 min, 2,46 GB. **Job di prova (05/11/2026): PASS per entrambi** (EoDT 63614407 → 63614439, baseline 63614441 → 63614442; 4 A100, DDP, coda di debug): primo job fermato dopo un'epoch da 300 step, secondo ripreso da `last.ckpt` ("Restored all states", EMA che continua a salire). Ogni job dura 1:34-1:51 min in tutto (avvio, 300 step, valutazione ridotta, checkpoint), quindi ≤ 0,2 s per step: stima ≤ 6 ore per una run di 12 epoch (~89.000 step), limite SLURM per il passo 10: 12 ore all'invio (job 63615651 e 63615654, 05/11/2026 19:20), ridotto a 8 ore mentre erano in coda (771° posto per priorità nella partizione), perché un limite più corto entra più facilmente nel backfill. RAM ≤ 11 GB per processo, CPU lontana dalla saturazione (~7 core su 32). Note: (a) Lightning avvisa che le loss di training a fine epoch sono registrate dal solo rank 0 (`sync_dist`): curve di training su 1/4 dei dati, la mAP invece è raccolta da tutti i rank (`merge_distributed_state`); da sistemare più avanti, non cambia il training; (b) le augmentation di training usano torchvision (§7.1), mentre i numeri del paper di RF-DETR sono con Albumentations: da dichiarare nel confronto con la Tabella 5 (§7.2). | Il run parte, la loss scende e l'AP sale, la valutazione gira a fine epoch, configurazione e commit salvati nella cartella di output (§3.7). La ripresa da checkpoint funziona (limite di 24 ore per job). Logging su W&B come in §7.3. Prima della run lunga, un **job di prova di 10-15 minuti** a risoluzione piena su più GPU (lo lancio io). **Non si modifica la ricetta in base a questa run.** Da risolvere prima della run, emersi al passo 4c: (1) **seed con DDP**: `seed_everything(seed + rank)` dà a ogni rank un seed diverso del `DistributedSampler`, quindi i 4 rank non si dividono il dataset (circa il 68% di immagini distinte per epoch, stima del subagent): va corretto, anche per la baseline, con un test; (2) query e teste si inizializzano prima del seed; (3) SLURM con `--ntasks-per-node=4` e `srun`; (4) pesi DINOv2 nella cache su `$WORK` e `HF_HUB_OFFLINE=1`; (5) RAM con 4×(7+7) worker; (6) un `output_dir` già usato non deve essere sovrascritto; (7) bf16 verificato nel job di prova. |
| | **Baseline** | |
| 7 | **Decisione sulla baseline** con Niccolò (compito mio, non dell'agente): configurazione, finestre, quale run lanciare per prima | §5 aggiornata, [DA CONFERMARE] risolti, file YAML in `configs/baseline/`. |
| 8 | Implementazione della baseline (§5, §8 punti 4 e 5): conversione DINOv2 14→16 con registri, opzione senza projector. **Il codice si può scrivere anche prima del passo 7**, perché risoluzione e layer del decoder sono solo valori nel YAML. | Caricamento DINOv2 a patch 16 con registri senza chiavi mancanti. Tutte le run della catena si costruiscono solo da YAML. **Test di equivalenza** tra il fork e `ref-rfdetr/` (stesso checkpoint, stessa immagine, output identico) sulla configurazione originale, per verificare che le modifiche non abbiano cambiato RF-DETR. Overfit su 20 immagini anche per la baseline. **Esito (passo 8c): PASS.** Overfit della baseline senza finestre (`baseline_medium_nowin_overfit.yaml`) con setup e criteri del passo 5 (2.400 step, 71 min sulla GTX 1650, picco 2,95 GB): modello ed EMA con mAP 50:95 1,000 e AP50 1,000; `loss_giou` dell'ultimo layer del decoder 0,0015. **Esito (passo 8d): PASS.** Overfit della baseline con finestre (`baseline_medium_win_overfit.yaml`, la baseline del passo 10), stesso setup e criteri (2.400 step, 60,5 min, picco 2,96 GB): modello ed EMA con mAP 50:95 1,000 e AP50 1,000; `loss_giou` 0,0016. La baseline converge più in fretta di EoDT `learned` (mAP 50:95 ≥ 0,85 intorno all'epoch 185): atteso, perché le query passano per un decoder dedicato; non è un confronto di prestazioni. In locale, su Windows, serve `PYTHONIOENCODING=utf-8` (la tabella di `rich` non si scrive in cp1252). |
| | **EoDT `selection` (modello principale)** | |
| 9 | Query `selection` | Top-Q corretto. b0 senza gradiente. Con Δ = 0 il box è uguale al riferimento (uguale a b0 con `refpoint_embed` a zero, cioè all'inizio). `enc_outputs` presente. Il cambio di `query_mode` avviene solo da YAML. Ripetere i test 4 e 5 (compreso l'overfit su coco_mini con gli stessi criteri), e verificare che `learned` funzioni ancora. **Esito (passo 9): PASS.** 9a: 228 test veloci e 27 `gpu`, equivalenza del primo stadio con il `Transformer` di RF-DETR (box identici). 9b: overfit di `eodt_vits_576_l2-3_selection_overfit.yaml` con setup e criteri del passo 5 (2.400 step, 65 min sulla GTX 1650, picco 3,01 GB): modello mAP 50:95 0,959 e AP50 0,964, EMA 0,992 e 1,000; `loss_giou` dell'ultimo blocco 0,0033. Nelle ultime 40 epoch il modello senza EMA oscilla (picchi in `loss_ce`, mAP 0,99 → 0,96) anche con learning rate quasi nullo; l'EMA resta stabile. Causa non nota. L'ipotesi "top-Q discreto + `query_feat` indicizzato per posizione nel ranking" è indebolita dagli overfit 8c e 8d: anche la baseline ha lo stesso meccanismo e non oscilla. Da tenere d'occhio nelle run del passo 10 (picchi di `loss_ce` su W&B), confrontando con la baseline. **Ripetuto l'11/12/2026 dopo le quattro correzioni dell'audit (commit aa9d105d: D5/D6, D2, D1; D7 non agisce in fp32): PASS.** Stesso YAML con `output_dir` e `run` nuovi (`output/eodt_vits_576_l2-3_selection_overfit_aa9d105d`): modello mAP 50:95 0,994 e AP50 1,000, EMA 0,994 e 1,000; `loss_giou` 0,0037; 67,0 min, picco 2,96 GB. Rispetto a prima converge un po' più tardi a metà training (EMA ≥ 0,85 all'epoch 232 contro 208, modello 268 contro 264). **L'oscillazione finale del modello senza EMA non c'è più:** nelle ultime 40 epoch la mAP del modello resta a 0,994 (prima fra 0,959 e 0,995) e `loss_ce` fra 0,049 e 0,058 (prima fra 0,076 e 0,215, con picchi); `loss_ce` finale 0,050 contro 0,132, `loss_ce_aux` 0,373 contro 0,511. Con un solo seed la scomparsa delle oscillazioni non si può attribuire a D1 o a D2. Curve a confronto in `output/overfit_comparison_aa9d105d.png`. |
| | **Confronto e ricetta** | |
| 10 | **Due run insieme**: EoDT `selection` e baseline **RF-DETR con finestre** (primo anello della catena, riaddestrato), ViT-S, stessa ricetta di partenza e stesse epoch. La ricetta si rifinisce (passo 11) sul riferimento vero, non su una baseline già privata di un componente. Gli anelli intermedi (senza finestre, senza projector) e l'ablazione `learned` si lanciano solo con la ricetta finale, dopo il passo 11 | Entrambe completate, curve su W&B confrontabili (stesse metriche, stessi intervalli di valutazione). **Esito (06/11/2026), ricetta di partenza, 12 epoch, COCO val2017, EMA:** EoDT `selection` (job 63615651) mAP 50:95 **0,3436**, AP50 0,5701, AP75 0,3541, durata del job 2:06 h; baseline RF-DETR con finestre (job 63615654) mAP 50:95 **0,4552**, AP50 0,6482, AP75 0,4838, durata 3:08 h. Valutato solo il modello EMA (default: `regular=0.0000` nel log significa "non valutato", non mAP nulla). Avviso di torchmetrics: più di 100 detection in alcune immagini, quelle a punteggio più basso ignorate: vale per entrambi i modelli, da approfondire prima del confronto con i paper (§6). Divario di ~11 punti: da analizzare (passo 11) prima di qualsiasi conclusione. Dettaglio (EoDT / baseline, epoch 12): AP small 0,117 / 0,168, medium 0,290 / 0,427, large 0,515 / 0,657 (divario su tutte le dimensioni, non solo sui piccoli); mAP per epoch EoDT 0,050 → 0,180 (ep. 2) → 0,344, baseline 0,185 → 0,346 (ep. 2) → 0,455 (divario 16,6 punti all'epoch 2, 11,2 all'epoch 12); loss di training finali più alte per EoDT (`loss_ce` 0,763 / 0,677, `loss_giou` 0,288 / 0,237): EoDT fa più fatica anche sui dati di training, quindi non è overfitting; se per poche epoch o per un limite dell'architettura va verificato con una run più lunga (correzione del 19/11); `cardinality_error_enc` 4,7 / 3,1 (primo stadio meno preciso); tempo per step 0,083 / 0,124 s (194 / 129 immagini/s). |
| 11 | **Rifinitura della ricetta** (§7.2), guardando entrambe le run. **Piano concordato con Niccolò il 06/11/2026:** (1) togliere il fattore `lr_component_decay`² sopra l'LLRD (`lr_component_decay: 1.0`, per EoDT e baseline) e rifare le due run su ViT-S, che costano poco; (2) poi ViT-L (EoDT con L2 = 4, baseline come in §0) con l'opzione migliore; (3) addestrare la configurazione più grande della Tabella 7 di RF-DETR "as is" con il nostro training, come upper bound in cui cambia solo il training (aggiornamento del 10/11/2026: si addestrano sia la 2XL sia la Max, poi si sceglie; §10); **Esito di (1) (12/11/2026), job 64067677 e 64067684, 12 epoch, EMA, stesse durate delle run del 06/11 (2:03 e 3:08 h).** EoDT `selection` lrcd1: mAP 50:95 **0,3594** (contro 0,3436), AP50 0,583, AP75 0,374, small 0,128, medium 0,305, large 0,537; baseline con finestre lrcd1: **0,4543** (contro 0,4552), AP50 0,646, AP75 0,484, small 0,162, medium 0,422, large 0,655. EoDT guadagna su tutte le metriche (+1,1/+2,2), la baseline resta uguale (differenze ≤ 0,6, entro il rumore atteso). Divario da 11,2 a **9,5** punti; il divario è minore in AP50 (6,3) che in AP75 (11,0), quindi EoDT trova gli oggetti ma li localizza meno bene (ipotesi da verificare). Lettura: il fattore `lr_component_decay`² penalizzava i blocchi L2, che in EoDT fanno da decoder. **Scelta:** ricetta lrcd1 (`lr_component_decay: 1.0`) come ricetta finale per tutti i modelli (da confermare con Niccolò). Un solo seed per modello; (4) latenza di tutte le configurazioni RF-DETR della Tabella 7 e di EoDT S, B e L (riferimento suggerito: script della repo di VidEoMT) | Ogni modifica provata su EoDT e baseline. Ricetta finale scritta in §7.1, con l'elenco delle configurazioni provate. La run `learned` (ablazione) si rifà con la ricetta finale. |
| | **Resto di EoDT** | |
| 12 | Group-DETR, variante (b) | Attention mask: i patch non vedono le query, i gruppi non si vedono tra loro. Ripetere i test 4 e 5. |
| 13 | Script di benchmark (§6). **Fatto in parallelo al passo 10** (la latenza non dipende dai pesi) | Stessa misura su EoDT, baseline e un checkpoint pubblicato di RF-DETR. Due job di `benchmark.sh` sulla A100, poi `benchmark.py compare`: parametri e MAC identici, **latenze medie entro il 2%** (soglia fissata prima del lancio). Esito locale: script funzionante su EoDT `selection`, baseline con finestre e Medium pubblicato; compilato uguale al non compilato (dopo la correzione di §8 punto 9). MAC con il forward di inferenza: EoDT `selection` 47,76 (L1 32,80 + L2 14,40 + primo stadio 0,46 + teste 0,10), baseline senza finestre 47,94 (ViT 43,61 + projector 1,87 + primo stadio 0,16 + decoder 2,26 + teste 0,05), baseline con finestre 39,64. Ripetibilità sulla GTX 1650 solo indicativa: EoDT 0,3%, baseline 8,4%, Medium 4,2% (i modelli RF-DETR oscillano di più). **Test sulla A100 (job 63658277 e 63658304, 06/11/2026): NON VALIDO come confronto.** La ripetibilità passa (differenze ≤ 1,1%), ma solo EoDT `learned` risulta compilato: gli altri 8 modelli sono ricaduti su eager per `BackendCompilerFailed` di Inductor (`TypeError: Expected a number but got Identity`), quindi le latenze non sono confrontabili con il protocollo (§6) né tra loro. L'errore colpisce tutti e soli i modelli con la query selection a due stadi: causa da individuare. Inoltre `compare` deve fallire se un modello non è compilato, e il controllo compilato/eager va reso indipendente dall'ordine delle query (differenze sui box ~1 anche in eager bf16 contro fp32, probabilmente per il riordino del top-Q: da verificare). **Esito valido (12/11/2026): PASS.** Benchmark sulla A100 con la correzione di §8 punto 10 (job 64060701 e 64060708): tutti e 14 i modelli compilati (yes/yes) e in bf16, differenze tra i due job ≤ 1,8%. Latenza media dei due job in ms, con i GMAC tra parentesi: EoDT S `selection` 4,15 (47,8); EoDT S `learned` 3,62 (47,3); EoDT B 4,75 (155,0); EoDT L 10,83 (503,1); baseline con finestre 8,27 (39,6); senza finestre 8,15 (47,9); senza projector 7,23 (46,2); RF-DETR pubblicati N 7,93 (15,9), S 7,24 (29,7), M 8,05 (39,1), L 8,41 (62,4); XL 8,80 (148,5), 2XL 8,88 (217,6), Max 15,12 (868,0). **Catena di ablazione:** senza finestre −0,1 ms, senza projector −0,9 ms, senza decoder (EoDT) −3,1 ms; EoDT S `selection` è circa 2 volte più veloce della baseline con finestre e del Medium pubblicato, a GMAC simili. **RF-DETR a batch 1 su A100 è limitato dall'overhead, non dal calcolo:** da N a 2XL la latenza resta fra 7,2 e 8,9 ms con GMAC da 16 a 218; il decoder (attention deformabile con `grid_sample`, che FlopCounterMode non conta) e le operazioni piccole pesano più dei MAC. Le differenze sotto 1 ms fra i modelli RF-DETR (per esempio N più lento di S) non vanno interpretate. I numeri definitivi si rimisurano sui modelli finali. **Benchmark a 17 modelli (job 64479272, 17/11/2026): COMPLETED**, confrontato con 64060701: i 14 modelli già misurati PASS, tutti compilati e in bf16, differenze ≤ 2,0%. Modelli nuovi, in ms con i GMAC tra parentesi: baseline B (decoder 2XL, 2 finestre) 8,67 (142,5); baseline L con decoder 2XL (2 finestre) 12,33 (444,4); baseline L con decoder Max (1 finestra) 13,34 (495,3). **Il vantaggio di EoDT si riduce con la taglia:** S 4,19 contro 8,18 ms (circa 2×); B 4,76 contro 8,67 ms (1,8×); L 10,88 contro 12,33 ms (1,13×, decoder 2XL) e 13,34 ms (1,23×, decoder Max). A L il ViT domina (EoDT-L 499 GMAC nel ViT, baseline 428 con 2 finestre e 477 con 1), mentre projector e decoder costano circa lo stesso a ogni taglia: il risparmio assoluto resta 1,5-2,5 ms, ma pesa meno. Con il decoder 2XL la baseline L ha meno GMAC di EoDT-L (444 contro 503) per le finestre. Pesi non addestrati: le baseline L si rimisurano dopo il training. |

### 9.1 Run della fase 1 (dopo l'audit del 07/12/2026)

Nove run con il codice dopo le quattro correzioni dell'audit (§0, "Allineamento a RF-DETR"). In comune: COCO, 12 epoch, 576 px, patch 16, ricetta lrcd1 (`lr_component_decay: 1.0`), bf16, 4 GPU con batch 4, seed 0 (**un solo seed per run**). `output_dir` e run W&B hanno il nome dello YAML e sono nuovi: le run vecchie non si sovrascrivono. Gli YAML sono controllati chiave per chiave da `tests/eodt/test_phase1_yaml.py`. **Stato (12/12/2026):** in coda su Leonardo.

| # | YAML (`configs/`) | Modello | Cosa isola |
|---|---|---|---|
| 1 | `eodt/eodt_vits_576_l2-3_selection_lrcd1_audit.yaml` | EoDT-S `selection`, L2 = 3 | Contro `eodt_vits_576_l2-3_selection_lrcd1`: le correzioni dell'audit |
| 2 | `eodt/eodt_vits_576_l2-3_learned_lrcd1_audit.yaml` | EoDT-S `learned`, L2 = 3 | Contro la 1: il tipo di query. Contro `eodt_vits_576_l2-3_learned_lrcd1`: le correzioni dell'audit |
| 3 | `eodt/eodt_vitl_576_l2-4_selection_lrcd1_audit.yaml` | EoDT-L `selection`, L2 = 4 | Contro `eodt_vitl_576_l2-4_selection_lrcd1`: le correzioni dell'audit |
| 4 | `eodt/eodt_vitl_576_l2-4_learned_lrcd1_audit.yaml` | EoDT-L `learned`, L2 = 4 | Contro la 3: il tipo di query. Contro `eodt_vitl_576_l2-4_learned_lrcd1`: le correzioni dell'audit |
| 5 | `baseline/baseline_vitb_576_2xldec_lrcd1.yaml` | Baseline ViT-B, decoder della 2XL, 2 finestre | Contro `baseline_vitl_576_2xldec_lrcd1`: il backbone. È il riferimento della 6 |
| 6 | `eodt/eodt_vitb_576_l2-3_selection_lrcd1_audit.yaml` | EoDT-B `selection`, L2 = 3 | Contro la 1: il backbone (ViT-S → ViT-B, stesso L2). Contro la 5: EoDT contro baseline a parità di backbone |
| 7 | `eodt/eodt_vitb_576_l2-3_learned_lrcd1_audit.yaml` | EoDT-B `learned`, L2 = 3 | Contro la 6: il tipo di query |
| 8 | `baseline/baseline_medium_win_gd13_lrcd1.yaml` | Baseline Medium con registri, 13 gruppi | Contro `baseline_medium_win_lrcd1`: Group DETR. Contro `rfdetr_medium_gd13`: i registri (§5) |
| 9 | `baseline/rfdetr_medium_gd1.yaml` | Medium senza registri, 1 gruppo | Contro `rfdetr_medium_gd13`: Group DETR. Contro `baseline_medium_win_lrcd1`: i registri (§5) |

- **"Le correzioni dell'audit" sono più di una:** lo YAML è lo stesso della run vecchia e cambia solo il codice, ma le correzioni agiscono tutte insieme, quindi queste run non dicono quale pesa. Per `selection` sono D1 e D2; per `learned` è D7. D5/D6 vale per entrambe, ma dà le stesse uscite a meno di arrotondamenti.
- **EoDT contro baseline non isola un componente:** tra la 5 e la 6 cambiano insieme finestre, projector e decoder. Il contributo di ciascuno si legge solo dalla catena (§5).
- **Da ViT-B a ViT-L** (6 → 3) cambiano il backbone e L2 (3 → 4).
- **Run 5, `out_feature_indexes` [3, 6, 9, 12] e 2 finestre:** sono i valori della 2XL, che è già su DINOv2-B, quindi non c'è niente da scalare (su ViT-L diventano [6, 12, 18, 24]). Restano globali i blocchi 3, 6 e 9 (base 0), 3 su 12 come nella Medium.

### 9.2 Run della fase 2 (epoch, L2, input e seed)

Dieci run. Le run 1-9 vengono dalla chiamata con Niccolò del 03/12/2026 (punti 16, 27, 37 e 38), la 10 serve a stimare il rumore. **Regola: ogni run cambia una sola cosa rispetto alla sua run di riferimento**, così la differenza si attribuisce solo a quella (risoluzione e patch contano come un fattore solo, l'input). Lo YAML è quello del riferimento con quella modifica, più `output_dir` e `run` nuovi; `tests/eodt/test_phase2_yaml.py` confronta i file interi e fallisce se cambia altro. Tutto il resto è come nella fase 1 (§9.1): 576 px, patch 16, lrcd1, bf16, 4 GPU con batch 4, seed 0 tranne la run 10.

| # | YAML (`configs/`) | Riferimento (12 epoch) | Unica modifica | Cosa isola |
|---|---|---|---|---|
| 1 | `baseline/baseline_vitb_576_2xldec_lrcd1_ep18.yaml` | `baseline_vitb_576_2xldec_lrcd1` (fase 1, run 5) | 18 epoch | Training più lungo sulla baseline B |
| 2 | `eodt/eodt_vitb_576_l2-3_selection_lrcd1_audit_ep18.yaml` | `eodt_vitb_576_l2-3_selection_lrcd1_audit` (fase 1, run 6) | 18 epoch | Training più lungo su EoDT-B |
| 3 | `eodt/eodt_vitb_576_l2-4_selection_lrcd1_audit.yaml` | `eodt_vitb_576_l2-3_selection_lrcd1_audit` (fase 1, run 6) | L2 = 4 (da 3) | Un blocco in più con le query su EoDT-B |
| 4 | `baseline/baseline_vitl_576_2xldec_lrcd1_ep18.yaml` | `baseline_vitl_576_2xldec_lrcd1` (già addestrata, §6) | 18 epoch | Training più lungo sulla baseline L |
| 5 | `eodt/eodt_vitl_576_l2-4_selection_lrcd1_audit_ep18.yaml` | `eodt_vitl_576_l2-4_selection_lrcd1_audit` (fase 1, run 3) | 18 epoch | Training più lungo su EoDT-L |
| 6 | `eodt/eodt_vitl_576_l2-6_selection_lrcd1_audit.yaml` | `eodt_vitl_576_l2-4_selection_lrcd1_audit` (fase 1, run 3) | L2 = 6 (da 4) | Due blocchi in più con le query su EoDT-L |
| 7 | `eodt/eodt_vitb_504p14_l2-3_selection_lrcd1_audit.yaml` | `eodt_vitb_576_l2-3_selection_lrcd1_audit` (fase 1, run 6) | Input 504 px, patch 14 | Meno pixel per token, a parità di token (1.296) |
| 8 | `eodt/eodt_vitb_720p20_l2-3_selection_lrcd1_audit.yaml` | `eodt_vitb_576_l2-3_selection_lrcd1_audit` (fase 1, run 6) | Input 720 px, patch 20 | Più pixel per token, a parità di token (1.296) |
| 9 | `eodt/eodt_vitb_880p20_l2-3_selection_lrcd1_audit.yaml` | `eodt_vitb_576_l2-3_selection_lrcd1_audit` (fase 1, run 6) | Input 880 px, patch 20 | L'input della 2XL: più pixel e più token (1.936) |
| 10 | `eodt/eodt_vitb_576_l2-3_selection_lrcd1_audit_seed1.yaml` | `eodt_vitb_576_l2-3_selection_lrcd1_audit` (fase 1, run 6) | `seed: 1` | Il rumore da seed |

- **Domanda delle 18 epoch:** se EoDT guadagna più della baseline (2 contro 1, 5 contro 4), una parte del divario è convergenza.
- **Cosa segue da 18 epoch:** il coseno del learning rate si allunga su 18 epoch, quindi la run **non** è quella da 12 con 6 epoch in più. Alla fine dell'epoch 12 il learning rate è ancora al 28% del massimo, mentre nella run da 12 è a zero: si confrontano solo i valori finali. Il warm-up resta di un'epoch, con gli stessi step (7.393), cioè 1/18 del training invece di 1/12. EMA, seed, ordine dei dati e learning rate massimi non cambiano.
- **Cosa segue da un L2 diverso:** (1) c'è un'uscita supervisionata per ogni blocco L2 (§3.5), tutte con lo stesso peso, quindi le uscite con la loss passano da 3 a 4 (run 3) e da 4 a 6 (run 6), più il primo stadio. Cambia quindi il peso relativo di ogni uscita e del primo stadio sul totale. La loss totale più alta non allunga i passi, almeno a inizio training: il clipping riporta comunque la norma del gradiente a 0,1 (al primo step è 13,6 con L2 = 3 e 27,3 con L2 = 4); (2) la query selection legge i patch dopo un blocco precedente, perché L1 = blocchi totali − L2: dopo il blocco 8 invece del 9 (run 3), dopo il 18 invece del 20 (run 6). Parametri, inizializzazione e learning rate di ogni blocco **non** cambiano, perché il decadimento dipende dalla posizione del blocco nel ViT e non da L2 (verificato sui gruppi dell'optimizer).
- **Cosa segue da un altro input (run 7-9):**
  - Token dei patch: 1.296 come il riferimento a 504/14 e 720/20, 1.936 a 880/20. Con Q = 300 la query selection sceglie quindi il 23% dei patch, ma solo il 15% a 880/20.
  - Pesi di DINOv2: a patch 14 il patch embedding è quello originale, a 16 (riferimento) e a 20 è ricampionato. Il positional embedding è interpolato sulla griglia 36×36 come nel riferimento, su 44×44 a 880/20; `positional_encoding_size` si calcola da solo e non è scritto nello YAML.
  - Le immagini di COCO arrivano a 640 px di lato: a 720 e 880 px vengono ingrandite, quindi ci sono più pixel ma non più dettaglio.
  - Non cambiano: learning rate di ogni blocco, pesi delle loss, warm-up, EMA, numero di step, ordine delle immagini, ritagli e box.
- **Limite del confronto per le run 7-9 (accettato il 13/12/2026):** query, teste, `enc_output` e `ref_point_head` partono da un'altra estrazione casuale rispetto al riferimento. Il seed e la regola di inizializzazione sono gli stessi, ma il backbone estrae prima i suoi pesi casuali (poi sostituiti da DINOv2), in quantità che dipende dalla patch e dalla griglia. Le run restano confrontabili, ma la differenza contiene anche questa parte di rumore. Il ViT preaddestrato parte invece dagli stessi pesi, a parte il ricampionamento. Le run 1-6 non hanno questo limite: la loro inizializzazione è identica al riferimento.
- **Run 10, il rumore da seed:** con `seed: 1` cambiano l'estrazione di query e teste, l'ordine delle immagini e le augmentation; tutto il resto è uguale. La sua distanza dal riferimento serve a leggere le differenze piccole di L2, input e 18 epoch. **Due seed danno solo un'idea grossolana del rumore:** è una sola differenza, un'altra coppia di seed potrebbe darne una molto più grande o più piccola, ed è misurata solo su EoDT-B a 12 epoch. Una differenza dello stesso ordine della run 10 non si presenta come risultato; una più grande è un indizio, non una prova.
- **Riferimento della run 4:** `baseline_vitl_576_2xldec_lrcd1` (job 64480279) è stata addestrata con il commit 030ad0f9. Da allora il training delle baseline non è cambiato: con il codice vecchio e quello attuale sono identici bit per bit inizializzazione, gruppi dell'optimizer, batch di training e loss, e sulla Medium anche i gradienti e i pesi dopo uno step.
- **Valutazione ufficiale:** `configs/eval/runs_phase2_vitb.yaml` (run 1-3), `configs/eval/runs_phase2_vitl.yaml` (run 4-6) e `configs/eval/runs_phase2_vitb_input_seed.yaml` (run 7-10, ognuna alla sua risoluzione).

## 10. Fuori dalla specifica (per ora)

Export, segmentazione, keypoint, modelli Plus (pacchetto `rfdetr_plus` e relativi checkpoint), FP8, NAS, Objects365.

Aggiornamento: le **CUDA graph** non sono più fuori dalla specifica. Fanno parte del protocollo di latenza attuale (§6), con le impostazioni del compilatore di Niccolò (commit 77977d8f, 01/12/2026). Riguardano solo il benchmark: il training delle nostre run non è compilato e non usa CUDA graph (`compile` e `cuda_graphs` di `ModelConfig` restano `False` in tutti i YAML).

Eccezione (Niccolò, 06/11/2026): le **architetture** XL, 2XL e Max della Tabella 7 di RF-DETR rientrano nel benchmark di latenza (costruite dalla tabella, pesi casuali, §6), e la Max viene addestrata "as is" come upper bound (§9, riga 11). Non si usano il codice del pacchetto `rfdetr_plus` né i suoi checkpoint.

Aggiornamento (Niccolò, 10/11/2026): come upper bound si addestrano **sia la 2XL sia la Max**, e si decide a posteriori quale riportare. I **valori di configurazione** di XL e 2XL in `rfdetr_plus` si possono leggere, solo per verificare il decoder ricavato (§6). L'architettura si reimplementa nel nostro codice e si addestra da zero con il nostro training: la licenza PML 1.0 riguarda file, codice e pesi distribuiti da Roboflow, non l'architettura. Non si copia codice di `rfdetr_plus` e **non si rilasciano** codice né checkpoint di queste configurazioni.

**Configurazione dell'upper bound (11/11/2026).**
- **Architettura della Tabella 7 "as is":** DINOv2-B **senza registri** come i checkpoint pubblicati; patch 20 (2XL, 880 px, griglia 44) e 12 (Max, 828 px, griglia 69); finestre, decoder e query della tabella; projector presente.
- **Pesi DINOv2-B:** ricampionati a patch 20 e 12 con lo stesso metodo della baseline (timm, FlexiViT per il patch embedding, interpolazione del positional embedding).
- **Training nostro:** la ricetta scelta al passo 11 per EoDT e baseline, stesse epoch, `group_detr: 1`, niente Objects365. Group DETR fa parte del training, non dell'architettura.
- **Lancio:** i training oltre le 24 h si spezzano in job in catena che si chiudono a fine epoch (`--stop-after-epoch`, `sbatch --dependency=afterok`).
- **Memoria:** eventuali aggiustamenti, se a 828 px non basta, si decidono con Niccolò.
- **Job di prova (11/11/2026): PASS per entrambi.** Coda di debug, 4 A100, batch 4 per GPU, 300 step e ripresa da `last.ckpt`:
  - 2XL: job 64193452 → 64193454;
  - Max: job 64193465 → 64193466;
  - tutti `COMPLETED` con codice 0, quindi la catena con `afterok` funziona; le due parti di ogni modello finiscono nella stessa run W&B.

  Misure:

  | Modello | Tempo per step | Memoria per GPU | 12 epoch con valutazione | Job da 24 h |
  |---|---|---|---|---|
  | 2XL | ~0,17 s | ~6,2 GB | ~4,5 h | 1 |
  | Max | ~0,30 s | ~11,3 GB | ~8 h | 1 |

  La memoria per GPU è su 64 GB, quindi nessun aggiustamento. Per confronto, la baseline Medium impiega 0,124 s per step. Coincide con le stime ottimistiche del piano.

## 11. Ambienti

Le versioni sono fissate in `requirements-eodt.txt` (generato da `requirements-eodt.in`), **uguale per PC e Leonardo**: Python 3.11, PyTorch 2.6.0 con CUDA 12.4, torchvision 0.21.0, timm 1.0.30, transformers 5.17.0, pytorch-lightning 2.6.6, torchmetrics 1.8.2.

| | PC (test, passi 1-5) | Leonardo (training) |
|---|---|---|
| Cartella | `C:/dev/tesi/rf-detr-eodt` | `/leonardo_work/IscrC_EoDT/tcentonz/rf-detr-eodt` |
| Dati | `C:/dev/tesi/data/coco_mini` (20 immagini, overfit) | COCO 2017 completo in `/leonardo_scratch/fast/IscrC_EoDT/coco` (`$FAST`: veloce, nessuna cancellazione per inattività) |
| Output | — | `/leonardo_work/IscrC_EoDT/tcentonz/runs/<nome esperimento>` |
| Ambiente | `.venv` (uv) | `/leonardo_scratch/fast/IscrC_EoDT/tcentonz/eodt-venv` (su `$FAST` dal 05/11/2026: su `$WORK` l'import di transformers 5, che legge centinaia di file piccoli, richiedeva ~5,5 min sul nodo di login e ~2,8 min su un nodo di calcolo; su `$FAST` 43 s e 24 s) |
| Attivazione | `.venv\Scripts\python.exe ...` | `module load python cuda && source /leonardo_scratch/fast/IscrC_EoDT/tcentonz/eodt-venv/bin/activate` |
| GPU | GTX 1650, 4 GB, **niente bf16** (fp32 o fp16) | 4× A100 64 GB per nodo |
| Chi lancia | l'agente (test) | io, a mano (l'agente scrive gli script SLURM) |

- **Nuove dipendenze:** solo con il mio consenso. Si aggiungono a `requirements-eodt.in` e si rigenera il file bloccato con `python -m uv pip compile pyproject.toml requirements-eodt.in --extra train --universal --python-version 3.11 -o requirements-eodt.txt`; poi si reinstalla su PC e Leonardo.
- **PyTorch sul PC:** va preso dall'indice CUDA (`--index-url https://download.pytorch.org/whl/cu124`), perché quello di PyPI per Windows è solo CPU. Su Linux quello di PyPI è già CUDA 12.4.
- **Leonardo senza internet sui nodi di calcolo:** pesi di DINOv2 (timm/Hugging Face) e dataset vanno scaricati prima, dal nodo di login, nella cache su `$WORK`.

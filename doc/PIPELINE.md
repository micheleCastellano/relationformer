# Pipeline del branch `pid2graph`

## 1. Obiettivo

Il branch riproduce la pipeline di Stürmer et al. ([arXiv:2411.13929](https://arxiv.org/abs/2411.13929)):
il Relationformer (vedi [introduction.md](./introduction.md)) viene addestrato per trasformare un
P&ID in un grafo **non orientato e tipizzato**:

- **nodi**: bounding box + classe. 7 classi di simboli (`general`, `valve`, `tank`, `pump`,
  `instrumentation`, `arrow`, `inlet/outlet`) e 3 classi "strutturali": `connector` (punto in cui una
  linea tocca un simbolo o piega), `crossing` (incrocio/diramazione) e `border_node` (punto in cui una
  linea esce dalla patch, esiste solo nelle patch);
- **archi**: connessioni tra nodi, di classe `solid` o `non-solid`.

Gli id di classe partono da 1; lo 0 è la classe "nessun oggetto" / "nessun arco" del modello
([pid2graph/constants.py](../pid2graph/constants.py)). I nodi annotati come `background` (nessuno ha
archi) vengono scartati in lettura.

```text
PID2Graph/Complete (.png/.jpg + .graphml)
        │  preprocess.py
        ▼
resize 7000x4500 → patch 1500x1500 (overlap ≥ 50%) → border node → resize 512x512
        │  split per tavola: train / val / test
        ▼
PIDPatchDataset + augmentation online
        │  train.py / engine.py
        ▼
ResNet-101 → deformable encoder → decoder con 400 object token + 1 relation token
        │                     │
   classi + box          MLP su coppie (o_i, o_j, r)
        │                     │
        └── loss: matching ungherese + CE/L1/GIoU sui nodi + CE sugli archi
        │
        ▼  evaluate.py
grafo per patch (graph_infer) ──► metriche "Patched"
        │  stitching: decay al bordo, filtro, NMS, WBF, pulizia
        ▼
grafo della tavola ──► metriche "Stitched" (symbol mAP, node AP, edge mAP)
```

## 2. Dataset e split

PID2Graph pubblicato su Zenodo contiene i tre insiemi che il paper usa **come test**
(`Dataset PID`, 500 tavole sintetiche di Paliwal et al.; `PID2Graph Synthetic`, 250; `PID2Graph OPEN100`,
12 tavole reali). I dati di training del paper (Synthetic 700 e 60 tavole reali) non sono pubblici,
quindi lo split è:

- `PID2Graph OPEN100`: solo test (come nel paper, sono le uniche tavole reali);
- `Dataset PID` e `PID2Graph Synthetic`: 10% delle tavole in test, il resto diviso 95:5 in train/val
  (rapporto del paper).

Lo split è fatto **per tavola** prima del patching, quindi nessuna patch di una tavola di test entra nel
training. Seed e frazioni sono opzioni di [preprocess.py](../preprocess.py) (`--seed`, `--test-frac`,
`--val-frac`, `--test-only`). Le statistiche del dataset sono in [statistiche-dataset.md](./statistiche-dataset.md).

## 3. Preprocessing ([preprocess.py](../preprocess.py), [pid2graph/patching.py](../pid2graph/patching.py))

1. ogni tavola viene portata a 7000x4500 px (paper: "resized to 4500x7000");
2. a `connector` e `crossing` viene assegnato un box quadrato uniforme (`--point-box`, 14 px), come per i
   nodi stradali del Relationformer originale;
3. la tavola viene divisa in patch 1500x1500 con overlap ≥ 50%: posizioni equispaziate
   (`grid_positions`), identiche a quelle della versione "Patched" ufficiale (x: 0, 687, …, 5500;
   y: 0, 750, …, 3000);
4. grafo di ogni patch (`extract_patch`):
   - un simbolo resta nella patch se ne è visibile almeno `--min-visible` (10%) dell'area; il box viene
     ritagliato al bordo (nel dataset "Patched" ufficiale i simboli tagliati sono mantenuti allo stesso modo);
   - un nodo puntiforme resta se il suo centro è nella patch;
   - ogni arco viene ritagliato con Liang-Barsky sul segmento tra i centri dei nodi: se esce dalla patch
     si crea un `border_node` (box 14 px interno alla patch) nel punto di uscita; un arco che attraversa
     la patch senza estremi interni genera due border node collegati;
5. l'immagine della patch viene ricampionata direttamente dall'immagine originale a 512x512
   (un solo ricampionamento, LANCZOS) e salvata in PNG; box e archi vanno nel JSON dello split;
6. le patch senza nodi vengono scartate in train/val (`--keep-empty` per tenerle) e mantenute in test,
   dove servono allo stitching.

Output: `images/<subset>/<tavola>/<patch>.png` e `train.json`/`val.json`/`test.json` con
`samples` (patch: file, tavola, offset, box in pixel 512, classi, archi `(i, j, classe)` con `i < j`) e
`plans` (grafo completo della tavola in coordinate 7000x4500, usato per valutare lo stitching).

## 4. Dataset e augmentation ([pid2graph/dataset.py](../pid2graph/dataset.py))

`PIDPatchDataset` restituisce l'immagine normalizzata (media/std ImageNet) e un target con `boxes`
(cx, cy, w, h normalizzati), `labels`, `edges`, `index`.

L'augmentation è online (il paper augmenta offline più volte ogni patch) e copre le trasformazioni
elencate nel paper: flip orizzontale/verticale, rotazioni di 90°, piccole rotazioni (±3°), riduzione
di scala (0.8–1.0: solo zoom-out, così nessun nodo esce dalla patch e il grafo resta valido),
luminosità/contrasto e blur gaussiano. I box dei simboli diventano il box che racchiude il box ruotato;
i nodi puntiformi si spostano con il loro centro e mantengono la dimensione.

## 5. Modello ([methods/relationformer/models/](../methods/relationformer/models/))

Il Relationformer è invariato nella struttura ([methods/relationformer/models/relationformer_2D.py](../methods/relationformer/models/relationformer_2D.py)):

- backbone ResNet-101 con FrozenBatchNorm (pesi ImageNet di torchvision), feature di `layer2..4` più un
  quarto livello ottenuto con una convoluzione con stride 2;
- encoder deformabile a 6 layer, decoder a 6 layer con 401 query: 400 object token e 1 relation token
  (paper, Tabella A1); il relation token fa cross-attention globale sull'immagine;
- per ogni object token: classe (11 logit, 0 = nessun oggetto) e box (refinement iterativo);
- testa relazioni: MLP su `[o_i, o_j, r]`, dove `o` è l'object token concatenato a logit e box, con
  3 uscite (nessun arco, solid, non-solid).

L'attenzione deformabile usa l'estensione CUDA compilata ([methods/relationformer/models/ops](../methods/relationformer/models/ops/), aggiornata alle
API di PyTorch 2.x e a CUDA 13); se non è disponibile si usa l'implementazione PyTorch
(`MODEL.DEFORM_ATTN_IMPL`), molto più lenta. L'operatore lavora sempre in fp32, quindi la mixed precision
(`TRAIN.AMP: bf16`) è compatibile.

## 6. Loss ([methods/relationformer/losses.py](../methods/relationformer/losses.py), [methods/relationformer/models/matcher.py](../methods/relationformer/models/matcher.py))

- matching ungherese query ↔ nodi GT con costo `3·classe + 2·L1 + 3·GIoU`;
- nodi: cross-entropy (peso 0.1 per "nessun oggetto"), L1 e GIoU sui box;
- archi: il grafo è non orientato, quindi ogni arco annotato è un positivo **in entrambe le direzioni**;
  i negativi sono coppie non adiacenti campionate a caso (`FG_EDGE_PER_IMG`, `BG_EDGE_PER_IMG`);
- pesi `W_BBOX, W_CLASS, W_CARD, W_NODE, W_EDGE = 2, 2, 1, 4, 3` (paper); la cardinalità serve solo
  al logging (non ha gradiente);
- le stesse loss sono applicate agli output intermedi dei 5 layer precedenti del decoder.

## 7. Training ([methods/relationformer/train.py](../methods/relationformer/train.py), [methods/relationformer/engine.py](../methods/relationformer/engine.py))

Loop PyTorch puro, con DDP tramite `torchrun` (sostituisce MONAI/Ignite del branch originale, non
compatibili con PyTorch 2.x). AdamW, LR 1e-4 (backbone 3e-5, `reference_points`/`sampling_offsets`
1e-5), weight decay 1e-4, StepLR, gradient clipping 0.1, 80 epoche, batch 20 (paper).

A ogni epoca: loss di validazione (calcolata solo sull'ultimo layer del decoder, quindi su una scala
diversa da quella di training, che include i layer ausiliari) e metriche sulle patch di validazione. Nella cartella
`trained_weights/runs/<exp>/` vengono salvati `config.yaml`, gli eventi TensorBoard, `last.pt` (per il
resume) e `best.pt` (minima loss di validazione: il paper interrompe il training quando la loss di
validazione smette di scendere). `--pretrain` carica solo i pesi del modello, per riprodurre le due fasi
del paper (pre-training e fine-tuning).

## 8. Inferenza e stitching

`graph_infer` ([methods/relationformer/inference.py](../methods/relationformer/inference.py)): un nodo esiste se l'argmax della
classe non è "nessun oggetto"; per ogni coppia non ordinata si media la probabilità calcolata nei due
ordini `(i, j)` e `(j, i)`; un arco esiste se `1 − p(nessun arco) ≥ EVAL.EDGE_THRESH`, con classe e
confidenza della classe più probabile.

Lo stitching ([pid2graph/stitching.py](../pid2graph/stitching.py), [pid2graph/pipeline.py](../pid2graph/pipeline.py)) segue i passi della sezione III-B:

1. confidenza abbassata vicino al bordo: `ĉ = c − α·exp(−3·|2d/S|)`, `α = 0.4`;
2. scarto delle predizioni con confidenza sotto `STITCH.SCORE_THRESH` e dei `border_node`;
3. box riportati in coordinate della tavola;
4. NMS senza distinzione di classe con soglia IoU alta (`NMS_IOU`);
5. WBF con soglia più bassa (`WBF_IOU`): box mediato pesando per confidenza, classe per voto pesato;
6. archi rimappati sui nodi fusi (per coppia si tiene l'arco più confidente), rimozione di self-loop e
   nodi isolati.

## 9. Metriche ([pid2graph/metrics.py](../pid2graph/metrics.py))

- **symbol mAP**: AP COCO (interpolazione a 101 punti) a IoU 0.5, media sulle classi di simbolo presenti;
- **node AP**: AP a IoU 0.5 di simboli, connector e crossing con un'unica classe (i border node sono esclusi);
- **edge mAP**: Algoritmo A1 del paper. Matching ungherese tra nodi GT e predetti sul GIoU; un arco
  predetto è TP se i nodi GT associati sono collegati da un arco della stessa classe, altrimenti FP; un
  arco GT senza arco predetto tra i nodi associati è FN. L'AP per classe è l'AP non interpolata
  (area sotto la curva precision-recall a gradini, come `sklearn.metrics.average_precision_score`), con
  i FN contati come positivi mai recuperati. Passarli a scikit-learn con confidenza 0 darebbe AP = 1 a un
  modello che non predice nessun arco. Come nell'algoritmo del paper, un
  arco predetto con classe sbagliata è un FP ma l'arco GT corrispondente non viene contato come FN.

Le predizioni vengono accumulate su tutto il dataset prima di calcolare le AP. `evaluate.py` riporta le
metriche per sottoinsieme sulle patch (*Patched*) e sulle tavole ricucite (*Stitched*), come la
Tabella III del paper.

## 10. Scelte non specificate dal paper

| Aspetto | Scelta | Dove |
|---|---|---|
| Dimensione box nodi puntiformi | 14 px (come i border node del dataset "Patched") | `--point-box` |
| Simboli tagliati dalla patch | mantenuti se visibili per almeno il 10% | `--min-visible` |
| Augmentation | online; scala 0.8–1.0, rotazioni ±3° | `AUGMENT` |
| Archi campionati nella loss | 60 positivi (×2 direzioni), 180 negativi per patch | `TRAIN.*_EDGE_PER_IMG` |
| Scheduler | StepLR a 60 epoche | `TRAIN.LR_DROP` |
| Soglie di stitching | score 0.3, NMS 0.8, WBF 0.55 | `STITCH` |
| IoU per NMS/WBF | i box più piccoli di 28 px vengono allargati solo per calcolare l'IoU, altrimenti lo stesso connector predetto da due patch con 2–3 px di scarto non verrebbe fuso | `STITCH.MIN_MATCH_SIZE` |
| Confidenza dei nodi fusi | media delle confidenze del cluster (WBF standard) | `weighted_boxes_fusion` |
| Archi lunghi | un arco più lungo di metà patch può non comparire intero in nessuna patch: lo stitching, come nel paper, non ricollega i border node | — |

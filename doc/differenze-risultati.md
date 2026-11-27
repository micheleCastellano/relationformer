# Perché i risultati possono differire da quelli del paper

Il paper di riferimento è Stürmer et al., *From Engineering Diagrams to Graphs: Digitizing P&IDs with
Transformers* ([arXiv:2411.13929](https://arxiv.org/abs/2411.13929)). I numeri ottenuti con la
pipeline di questo branch (vedi [PIPELINE.md](./PIPELINE.md)) non sono direttamente confrontabili con
quelli della Tabella III del paper. Questo documento raccoglie le cause, ordinate per impatto atteso.

Valori del paper per il Relationformer, da usare come riferimento:

| Dataset | Patched: symbol mAP | Patched: node AP | Patched: edge mAP | Stitched: symbol mAP | Stitched: node AP | Stitched: edge mAP |
|---|---|---|---|---|---|---|
| PID2Graph OPEN100 | 73.49 | 82.18 | 76.79 | 73.14 | 83.63 | 75.46 |
| PID2Graph Synthetic | 78.62 | 87.44 | 93.86 | 78.36 | 96.89 | 88.95 |
| Dataset-P&ID | 80.32 | 96.59 | 92.46 | 76.69 | 97.72 | 95.07 |

## 1. Dati di training diversi (impatto alto)

Il rilascio pubblico di PID2Graph contiene solo i tre insiemi che il paper usa **per il test**: le
medie di nodi e archi per tavola coincidono con le righe "Test" della Tabella A3 (vedi
[statistiche-dataset.md](./statistiche-dataset.md)). I dati di training del paper non sono pubblici:

| | Paper | Questa pipeline |
|---|---|---|
| Pre-training | 2000 tavole *Synthetic 700* (700 template di simboli diversi), 170 944 patch | nessuno |
| Training / fine-tuning | 500 tavole sintetiche + 60 tavole reali annotate a mano (~37% delle patch da dati reali) | 428 tavole di Dataset PID + 214 di PID2Graph Synthetic, ~25 800 patch |
| Dati reali nel training | sì (60 tavole) | **no** |

Conseguenze:

- **Nessun dato reale in training.** L'ablation del paper (sezione A5) mostra che il Relationformer
  addestrato solo su dati sintetici peggiora molto su OPEN100. È la differenza che più probabilmente
  abbasserà i risultati su OPEN100.
- **Meno varietà di simboli.** Synthetic 700 usa 700 template di simboli da fonti diverse; qui il
  training vede solo i simboli di Dataset PID (Paliwal et al.) e quelli ISO 10628 di PID2Graph
  Synthetic. La classe `general`, già la più confusa nel paper, ne risentirà di più.
- **Training e test molto più simili.** Le tavole di test di Dataset PID e Synthetic provengono dagli
  stessi generatori e usano gli stessi simboli delle tavole di training. Su questi due insiemi i
  risultati possono quindi risultare **più alti** del paper, che non vedeva mai questi generatori in
  training. Non è un vantaggio del modello, ma un test meno difficile.
- **Una sola fase di training.** Il paper fa pre-training e poi fine-tuning, fermandosi quando la loss
  di validazione si stabilizza. La pipeline supporta il fine-tuning (`--pretrain`), ma non c'è un
  secondo dataset con cui farlo.

## 2. Insiemi di test diversi (impatto alto)

| Dataset | Paper (test) | Questa pipeline (test) |
|---|---|---|
| PID2Graph OPEN100 | 12 tavole | 12 tavole (le stesse) |
| PID2Graph Synthetic | 250 tavole | 25 tavole (10%; le altre sono usate per train/val) |
| Dataset PID | 500 tavole | 50 tavole (10%) |

- Su Synthetic e Dataset PID la valutazione avviene su un sottoinsieme 10 volte più piccolo, scelto
  con un seed: i numeri hanno più varianza e dipendono dallo split (`--seed`, `--test-frac` di
  [preprocess.py](../preprocess.py)).
- Il "Dataset-P&ID" del paper è stato convertito dagli autori dal formato originale di Paliwal et al.
  (32 classi, segmenti di linea, un'unica classe di arco). Il `Dataset PID` di PID2Graph usa invece le
  classi `solid`/`non-solid`: non è garantito che sia esattamente lo stesso test set.
- OPEN100 contiene solo 12 tavole: pochi simboli rari (ad esempio 16 pompe e 35 serbatoi) possono
  spostare la symbol mAP di diversi punti.

## 3. Classi assenti o rare in training (impatto medio)

- `inlet/outlet` compare **solo** in OPEN100 (96 istanze), che è riservato al test. Il modello non
  può mai predire questa classe: l'AP di `inlet/outlet` sarà 0 e abbasserà la symbol mAP di OPEN100
  di circa 1/7.
- `pump` e `tank` compaiono in training solo in PID2Graph Synthetic (poche migliaia di istanze),
  quindi saranno riconosciuti peggio.
- `non-solid` non compare in OPEN100: lì l'edge mAP è calcolata solo sulla classe `solid` (lo stesso
  accade nel paper).

## 4. Dettagli che il paper non specifica (impatto medio)

Per i dettagli che il paper non indica sono state fatte scelte ragionevoli, elencate nella sezione 10
di [PIPELINE.md](./PIPELINE.md). Ciascuna può spostare i risultati.

- **Box dei nodi puntiformi.** Connector, crossing e border node hanno box di 14 px nella patch da
  1500 px, cioè meno di 5 px nella patch da 512 px vista dalla rete. Con soglia IoU 0.5 bastano 1–2 px
  di errore per perdere il match: **node AP ed edge mAP dipendono molto da questa scelta**
  (`--point-box`). Il paper dice solo che il box ha "dimensione uniforme".
- **Simboli tagliati dalla patch.** Vengono mantenuti se ne è visibile almeno il 10% dell'area. È una
  regola ricavata dal dataset "Patched" ufficiale, non dichiarata nel paper.
- **Patching di OPEN100 e Synthetic.** Nel dataset "Patched" ufficiale OPEN100 è tagliato con
  sovrapposizione del 75% e Synthetic con patch da 2000 px. Qui tutti gli insiemi usano 1500 px con
  sovrapposizione del 50%, come descritto nel testo del paper.
- **Augmentation.** Il paper augmenta offline più volte ogni patch (ogni tavola reale tre volte più
  di quelle sintetiche) e non fornisce intervalli. Qui l'augmentation è online: rotazioni ±3°, scala
  0.8–1.0, luminosità/contrasto ±20%, blur.
- **Iperparametri non riportati:** scheduler (qui StepLR a 60 epoche), numero di coppie campionate per
  la loss sugli archi (60 positivi, 180 negativi), dropout, criterio di arresto (qui `best.pt` = minima
  loss di validazione).
- **Stitching.** Il paper non indica la soglia di confidenza, le soglie IoU di NMS ("alta") e di WBF
  ("più bassa"), né come si calcola la confidenza dei box fusi. Qui: 0.3, 0.8, 0.55; media delle
  confidenze; box piccoli allargati a 28 px solo per calcolare l'IoU. La differenza fra risultati
  *Patched* e *Stitched* dipende direttamente da queste scelte.
- **Inferenza.** Le soglie per considerare esistente un nodo o un arco (`EVAL.NODE_THRESH`,
  `EVAL.EDGE_THRESH`) non sono indicate nel paper e influenzano l'edge mAP.

## 5. Implementazione delle metriche (impatto medio-basso)

- **symbol mAP / node AP:** qui si usa l'AP in stile COCO con interpolazione a 101 punti, accumulando
  le predizioni su tutto il dataset. Il paper non dice quale libreria abbia usato. Altre convenzioni
  (VOC a 11 punti, media per immagine) danno valori diversi di qualche punto.
- **node AP sulle patch:** i border node sono esclusi dall'AP dei nodi (il paper parla di "symbols,
  crossings and ankles"). Non è chiaro come li abbia trattati il paper nella valutazione per patch.
- **edge mAP:** l'Algoritmo A1 è seguito alla lettera, ma con due scelte interpretative:
  1. i falsi negativi abbassano la recall ma non entrano nella curva precision-recall (passarli a
     scikit-learn con confidenza 0 darebbe AP = 1 a un modello senza archi);
  2. un arco predetto con la classe sbagliata è un FP, ma l'arco vero non conta come FN. Questo
     rende l'edge mAP un po' più ottimista. Se il paper avesse contato anche questi FN, i suoi valori
     sarebbero più bassi a parità di modello.
- **Accumulo:** le AP sono calcolate sull'insieme di tutte le patch o tavole, non come media per
  tavola. L'Algoritmo A1 è scritto per un singolo grafo e non chiarisce come aggregare.

## 6. Ambiente di calcolo e casualità (impatto basso-medio)

- **Batch e GPU.** Il paper usa batch 20 su una singola GPU da 48 GB. Sul cluster lo stesso batch
  totale distribuito su più GPU (DDP) dà un'ottimizzazione equivalente ma non identica (ad esempio la
  normalizzazione della loss sui box è mediata tra i processi). Con batch più piccoli andrebbe adattato
  il learning rate. Sul portatile (8 GB) entra solo batch 2: lì servono solo prove funzionali, non
  risultati.
- **Mixed precision.** Con `--amp bf16` i risultati possono discostarsi leggermente da quelli in fp32.
- **Versioni del software.** PyTorch 2.14, torchvision (pesi ImageNet `IMAGENET1K_V1`) e kernel di
  attenzione deformabile aggiornato: possono differire di poco numericamente dall'ambiente degli autori,
  che non è documentato.
- **Varianza tra run.** Seed, split, campionamento degli archi negativi e augmentation cambiano da run
  a run. Con test set piccoli (OPEN100) è consigliabile ripetere il training con più seed e riportare
  media e deviazione standard.

## 7. Come rendere il confronto più solido

1. Riportare i risultati **per sottoinsieme** e trattare OPEN100 come l'unico confronto davvero
   comparabile (stesse tavole di test del paper), tenendo presente l'assenza di dati reali in training.
2. Riportare la symbol mAP di OPEN100 anche **escludendo `inlet/outlet`**, la classe mai vista in
   training (i valori per classe sono in `metrics.json`).
3. Fare un'ablation su `--point-box` e sulle soglie di stitching, perché sono le scelte non
   documentate con più effetto su node AP ed edge mAP.
4. Ripetere training e valutazione con almeno 3 seed (`DATA.SEED` e `--seed` del preprocessing).
5. Per un confronto più vicino al protocollo del paper su Synthetic e Dataset PID, addestrare su uno
   dei due e testare sull'altro **intero**: per esempio `--test-only "PID2Graph OPEN100" "PID2Graph Synthetic"`
   in preprocessing, così il generatore di Synthetic non è mai visto in training.

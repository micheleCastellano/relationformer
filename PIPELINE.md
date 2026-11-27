# Pipeline del branch `scene_graph`

## 1. Obiettivo e ambito

Come descritto in [introduction.md](./introduction.md), Relationformer trasforma un'immagine in un grafo, predicendo congiuntamente oggetti e relazioni. Questo branch implementa il caso **scene graph generation 2D**:

- i nodi sono oggetti, con classe e bounding box;
- gli archi sono relazioni semantiche **dirette** tra soggetto e oggetto;
- una relazione e' una tripla `(indice_soggetto, indice_oggetto, predicato)`.

Per esempio, due nodi `persona` e `bicicletta` possono essere collegati dal predicato `riding`. Invertire soggetto e oggetto cambia il significato della relazione.

Il percorso principale usa Visual Genome, un backbone ResNet-50 e un transformer deformabile. Sono presenti anche un loader Open Images e un backbone Swin, ma non costituiscono il percorso predefinito e non tutte le componenti a valle sono generalizzate.

Questo documento descrive il codice del branch, non soltanto l'architettura teorica. Le anomalie osservate staticamente sono riportate nella sezione finale; non e' stata eseguita una sessione di training.

## 2. Vista d'insieme

```text
Configurazione YAML + argomenti CLI
                    |
                    v
Immagini RGB + annotazioni di oggetti e relazioni
                    |
                    v
Dataset -> trasformazioni congiunte -> DataLoader
                    |
                    v
Padding e maschera delle immagini: NestedTensor
                    |
                    v
Backbone -> feature multiscala + positional encoding
                    |
                    v
Proiezione delle feature -> encoder deformabile
                    |
                    v
Decoder: query oggetto + un token globale di relazione
                    |
             +------+------+
             |             |
             v             v
       Classi e box    Embedding oggetti e relazione
             |             |
             |       Coppie soggetto-oggetto
             |             |
             |       MLP delle relazioni + frequency bias
             |             |
             +------+------+
                    |
         +----------+----------+
         |                     |
         v                     v
 TRAINING                  VALUTAZIONE
 Matching ungherese        Selezione oggetti non-background
 Loss oggetti/relazioni    Tutte le coppie dirette distinte
 Backpropagation          Probabilita' dei predicati
 AdamW + scheduler        AP oggetti, Recall e mean Recall
         |                     |
         v                     v
 Checkpoint e TensorBoard  Statistiche e report testuale
```

La testa delle relazioni non viene eseguita direttamente nel `forward` del modello: gli embedding restituiti dal transformer vengono usati dal criterio durante il training e da `graph_infer` durante la valutazione.

## 3. Mappa dei file

| Componente | File principali | Responsabilita' |
|---|---|---|
| Introduzione e istruzioni | [introduction.md](./introduction.md), [README.md](./README.md) | Contesto scientifico e istruzioni originali |
| Configurazione | [configs/scene_2d.yaml](./configs/scene_2d.yaml) | Dataset, modello, loss, training e metriche |
| Avvio | [train.py](./train.py) | CLI, distribuzione, costruzione delle componenti, resume ed evaluation |
| Dataset | [dataset_scene.py](./dataset_scene.py), [open_image.py](./open_image.py) | Lettura immagini e annotazioni |
| Preprocessing | [transforms.py](./transforms.py), [utils.py](./utils.py) | Augmentation, normalizzazione e collate |
| Costruzione modello | [models/__init__.py](./models/__init__.py), [models/relationformer_2D.py](./models/relationformer_2D.py) | Factory e modello RelationFormer |
| Feature visive | [models/deformable_detr_backbone.py](./models/deformable_detr_backbone.py), [models/swin_transformer.py](./models/swin_transformer.py), [models/position_encoding_2D.py](./models/position_encoding_2D.py) | Backbone e codifica posizionale |
| Transformer | [models/deformable_detr_2D.py](./models/deformable_detr_2D.py), [models/ops/](./models/ops/) | Encoder/decoder e operatori deformabili |
| Supervisione | [models/matcher_scene.py](./models/matcher_scene.py), [losses.py](./losses.py) | Assegnamento oggetti e loss |
| Prior relazionale | [datasets/sparse_targets.py](./datasets/sparse_targets.py), [datasets/get_dataset_counts.py](./datasets/get_dataset_counts.py) | Bias condizionato alle classi della coppia |
| Loop di training | [trainer.py](./trainer.py) | Iterazione, gradienti, handler e checkpoint |
| Inferenza | [inference.py](./inference.py) | Conversione delle predizioni in oggetti e relazioni |
| Valutazione | [evaluator_sg.py](./evaluator_sg.py), [util/sg_recall.py](./util/sg_recall.py), [metrics/](./metrics/) | Metriche sugli oggetti e sul grafo |
| Script accessori | [batch_run_meanrecall.py](./batch_run_meanrecall.py), [run_batch_inference.py](./run_batch_inference.py), [viusalize_obj_rels.py](./viusalize_obj_rels.py), [debug_relationformer.ipynb](./debug_relationformer.ipynb) | Esperimenti batch, prototipi e visualizzazione |

La cartella [datasets/](./datasets/) include inoltre infrastruttura ereditata per COCO, panoptic, sampler e prefetching. Non va confusa con il loader principale di Visual Genome, che si trova in [dataset_scene.py](./dataset_scene.py). Analogamente, gli helper per altri problemi image-to-graph presenti in [utils.py](./utils.py) non fanno parte del percorso scene graph.

## 4. Configurazione e avvio

L'entry point principale e' [train.py](./train.py). Legge il YAML, lo converte in oggetti accessibili tramite attributi e applica gli override CLI:

- `--config`: configurazione da caricare;
- `--exp_name`: nome esperimento, obbligatorio;
- `-b`: batch size per processo, obbligatorio;
- `--resume`: checkpoint da riprendere;
- `--device`, `--cuda_visible_device`, `--nproc_per_node`: device e processi;
- `--debug`: worker a zero e dataset ridotti;
- `--eval`: esegue l'evaluator invece del trainer;
- `--mR`: abilita mean Recall;
- `--run_on` e `--run_mode`: argomenti presenti, con limitazioni descritte sotto.

L'avvio usa `ignite.distributed.Parallel` con backend `gloo`. I DataLoader, il modello e l'optimizer sono adattati con `igdist.auto_dataloader`, `auto_model` e `auto_optim`. Le metriche usano anche primitive `torch.distributed`, quindi il contesto distribuito ha un ruolo anche nelle statistiche.

### Parametri del percorso predefinito

Da [configs/scene_2d.yaml](./configs/scene_2d.yaml):

| Gruppo | Valori principali |
|---|---|
| Dataset | Visual Genome, 150 classi oggetto, 50 predicati |
| Backbone | ResNet-50, feature intermedie su 3 livelli |
| Transformer | Dimensione 512, 8 teste, 6 layer encoder e 6 decoder |
| Feature transformer | 4 livelli: 3 dal backbone e uno aggiuntivo |
| Query | 201 totali: 200 query oggetto e 1 query relazione |
| Teste | Refinement box, output intermedi e loss ausiliarie abilitati |
| Relazioni | Embedding arricchiti, dropout e normalizzazione; frequency bias attivo |
| Training | 25 epoche, AdamW, LR principale `1e-4`, LR backbone `3e-5` |
| Scheduler | StepLR, step a 23 epoche |
| Campionamento archi | Fino a 25 positivi e 75 negativi per immagine |
| Valutazione | Intervallo 1 epoca; mean Recall e predicati multipli abilitati |

Non ogni campo del YAML controlla effettivamente il percorso attivo: ad esempio il clipping e' hardcoded nel trainer e le trasformazioni non usano `IM_SCALE` come dimensione fissa.

## 5. Ingresso dati

### 5.1 Visual Genome

Il percorso costruito da `build_scene_graph_data` in [dataset_scene.py](./dataset_scene.py) legge:

- immagini dalla directory `DATA.VG_IMAGES`;
- metadati da `DATA.IM_DATA_FN`;
- box, classi, relazioni e split dall'HDF5 `DATA.VG_SGG_FN`;
- dizionario delle categorie da `DATA.LABEL_DATA_DIR` per la valutazione per predicato;
- il file configurato in `DATA.FREQ_BIAS` per il prior, se sono soddisfatte le condizioni del loader.

Il layout previsto dal README e' sotto `data/visual_genome`, con immagini `VG_100K` e annotazioni Stanford in `stanford_filtered`. Il campo `PROPOSAL_FN` esiste ma non viene usato nel percorso principale: non e' una pipeline a due stadi basata su proposal esterne.

`load_graphs`:

1. seleziona lo split HDF5 (`0` per train, `2` per test);
2. esclude immagini prive di box e, di default, prive di relazioni;
3. converte le box da `(cx, cy, w, h)` a `(x1, y1, x2, y2)`;
4. converte gli indici globali delle relazioni in indici locali all'immagine;
5. di default sceglie casualmente un solo predicato per ogni coppia diretta duplicata.

`load_image_filenames` esclude quattro immagini note come corrotte e raccoglie quelle presenti su disco. `get_dataset` combina i risultati in dizionari con `id`, `image`, `boxes`, `label`, `edges`.

Con il default `VG_TEST: True`, il ramo `mode='split'` usa le prime 5000 immagini dello split train come validation e le restanti come training; il test viene caricato ma non usato. Il comportamento dell'altro valore presenta un'incoerenza, descritta nella sezione 12.

### 5.2 Campione e target

`visual_genome_loader.__getitem__` apre l'immagine RGB, riporta le box dalla scala VG alle coordinate dell'immagine e crea:

| Campo | Forma / significato |
|---|---|
| Immagine | Dopo le trasformazioni: tensor `[3, H, W]` |
| `boxes` | `[N, 4]`, alla fine normalizzate in formato `(cx, cy, w, h)` |
| `labels` | `[N]`, classi degli oggetti |
| `edges` | `[R, 3]`, indici locali soggetto/oggetto e ID del predicato |
| `iscrowd` | `[N]`, inizializzato a zero |
| `image_id` | Identificativo immagine |
| `orig_size` | `[H_originale, W_originale]` |
| `size` | Dimensioni aggiornate dalle trasformazioni di resize/crop |

Nel percorso softmax predefinito, la classe `0` rappresenta il background; le classi oggetto sono `1..150` e i predicati `1..50`.

Se gli oggetti superano `NUM_QUERIES - 2`, il loader ne campiona un sottoinsieme e rimuove/rimappa le relazioni coinvolte. Con 201 query, il limite applicato alle annotazioni e' quindi **199 oggetti**, anche se il modello dispone di 200 query oggetto.

### 5.3 Trasformazioni

Le trasformazioni attive vengono importate dal file [transforms.py](./transforms.py) alla radice:

- training: flip orizzontale casuale, resize multiscala, oppure resize seguito da crop casuale e nuovo resize;
- scale di training: da 480 a 800; il resize finale limita il lato lungo a 800;
- validation: resize con scala 800 e lato lungo massimo 800, mantenendo il rapporto d'aspetto;
- conversione a tensor e normalizzazione ImageNet con media `[0.485, 0.456, 0.406]` e deviazione standard `[0.229, 0.224, 0.225]`.

Il crop elimina box con area nulla e ricostruisce gli archi con gli indici degli oggetti rimasti. La normalizzazione converte le box in coordinate centro/dimensioni divise per larghezza e altezza dell'immagine trasformata.

La funzione `image_graph_collate_scene_graph` in [utils.py](./utils.py) raggruppa immagini e target senza impilare immagini di dimensioni diverse. Il padding viene eseguito successivamente dal modello.

### 5.4 Variante Open Images

Con `DATA.DATASET='OI'`, [dataset_scene.py](./dataset_scene.py) costruisce `OIDataset` da [open_image.py](./open_image.py), usando percorsi hardcoded sotto `data/open-imagev6`. Sono previsti JSON train/validation VRD e un dizionario categorie.

Questa variante riutilizza le trasformazioni e il formato immagine/target, ma non basta cambiare il nome del dataset per garantire compatibilita' end-to-end: il frequency bias e le metriche contengono assunzioni specifiche di Visual Genome.

## 6. Modello: dalle immagini agli embedding

### 6.1 Factory, padding e backbone

[models/__init__.py](./models/__init__.py) richiama `build_relationformer` in [models/relationformer_2D.py](./models/relationformer_2D.py).

All'ingresso, una sequenza di immagini diventa un `NestedTensor`: tensor batch con padding e maschera che identifica le zone non valide. Il backbone propaga tale maschera alle feature.

Nel default ResNet-50:

- vengono estratte `layer2`, `layer3`, `layer4`;
- gli stride sono 8, 16 e 32;
- i canali sono 512, 1024 e 2048;
- il backbone usa FrozenBatchNorm;
- gli stadi iniziali restano congelati; `layer2..4` sono addestrabili se il backbone e' abilitato al training.

Ogni feature viene proiettata a 512 canali con convoluzione `1x1` e GroupNorm. Una convoluzione `3x3`, stride 2, produce il quarto livello richiesto dal transformer. Alle feature si associano maschere e positional encoding sinusoidali.

Se il nome del backbone contiene `swin`, la factory seleziona invece [models/swin_transformer.py](./models/swin_transformer.py).

### 6.2 Encoder e decoder

L'encoder di [models/deformable_detr_2D.py](./models/deformable_detr_2D.py) integra le feature multiscala tramite attenzione deformabile. Gli operatori specializzati sono contenuti in [models/ops/](./models/ops/).

Con `TWO_STAGE=False`, le query sono embedding appresi di dimensione `2 * hidden_dim`, separati dal transformer in componente posizionale e contenuto.

Ogni layer del decoder:

1. esegue self-attention su tutte le query, mettendo in comunicazione oggetti e token relazione;
2. esegue cross-attention deformabile delle query oggetto sulle feature visive;
3. esegue cross-attention multi-head globale del token relazione sulla memoria visiva;
4. applica feed-forward, dropout, connessioni residue e normalizzazione.

Il token relazione e' sempre l'ultimo token. Non rappresenta un singolo arco: fornisce contesto condiviso a tutte le coppie di oggetti.

### 6.3 Teste oggetto e output

Per ogni query oggetto, il modello produce:

- logits di classe tramite una testa lineare;
- box normalizzata tramite una MLP a tre layer e sigmoid.

Con `WITH_BOX_REFINE=True`, le teste per layer correggono iterativamente le coordinate rispetto ai reference point. Gli output intermedi consentono supervisione ausiliaria.

Il `forward` restituisce `(h, out)`:

| Output, nel default | Forma |
|---|---|
| `out['pred_logits']` | `[B, 200, 151]`, logits dell'ultimo layer |
| `out['pred_boxes']` | `[B, 200, 4]`, box dell'ultimo layer |
| `out['aux_outputs']` | 5 dizionari di logits e box intermedi |
| `out['attn_map']` | Mappe di attenzione restituite dal decoder |
| `h = (object_embedding, relation_embedding)` in evaluation | `[B, 200, 667]` e `[B, 512]` |
| `h` durante training con loss ausiliarie | `[6, B, 200, 667]` e `[6, B, 512]` |

La dimensione oggetto 667 deriva da `512 + 151 + 4`: con `ADD_EMB_REL=True`, il modello concatena embedding oggetto, logits di classe e box. Il dropout relazionale e' applicato alla componente embedding oggetto.

### 6.4 Classificatore delle relazioni

Per ogni coppia ordinata `(i, j)`, si concatena:

```text
embedding arricchito del soggetto i
+ embedding arricchito dell'oggetto j
+ token globale di relazione
```

Nel default l'ingresso ha dimensione `667 + 667 + 512 = 1846`. La MLP `relation_embed`, con normalizzazione e dropout abilitati, produce 51 logits: background relazionale piu' 50 predicati.

Il frequency bias aggiunge un vettore di logits dipendente dalla coppia di classi. L'intento e' fornire un prior statistico sui predicati frequenti per quei tipi di oggetto. In training vengono usate le classi ground truth degli oggetti associati; in inferenza le classi predette.

Il bias e' un modulo separato dal modello principale, con embedding addestrabile; il suo caricamento e salvataggio presentano limitazioni importanti.

## 7. Supervisione e loss

### 7.1 Matching ungherese

[models/matcher_scene.py](./models/matcher_scene.py) costruisce una matrice di costo tra query oggetto e annotazioni:

```text
costo = 3 * costo_classe + 2 * distanza_L1_box + 3 * costo_GIoU
```

Il costo classe predefinito e' la probabilita' negativa della classe target. SciPy `linear_sum_assignment` risolve l'assegnamento uno-a-uno. Le query non assegnate vengono supervisionate come background.

Non viene effettuato un matching indipendente degli archi: le annotazioni relazionali vengono rimappate attraverso il matching degli oggetti.

### 7.2 Termini della loss

[losses.py](./losses.py) calcola:

| Chiave | Termine | Peso default |
|---|---|---|
| `class` | Cross-entropy oggetti, peso background 0.1 | 2 |
| `nodes` | L1 sulle quattro coordinate delle box associate | 4 |
| `boxes` | `1 - GIoU` sulle box associate | 2 |
| `edges` | Cross-entropy sui predicati delle coppie campionate | 3 |
| `cards` | Errore di cardinalita', non differenziabile | 1 |

La loss finale e':

```text
L = 2*L_class + 4*L_nodes + 2*L_boxes + 3*L_edges + L_cards
    + gli stessi termini pesati per i layer ausiliari
```

`nodes` non e' una regressione separata di punti: in questo branch usa le box. `cards` compare nel totale ma, usando argmax e conteggi, non fornisce gradienti utili al training.

La loss box e' normalizzata sul numero medio di annotazioni tra i processi, con minimo 1.

### 7.3 Campionamento delle relazioni

Per ogni immagine il criterio:

1. mantiene gli archi tra oggetti associati dal matcher;
2. rimappa gli indici delle annotazioni nell'ordine degli oggetti associati;
3. genera come negativi le coppie dirette distinte senza relazione annotata;
4. campiona fino a 25 archi positivi e 75 negativi;
5. assegna predicato `0` ai negativi e mescola le coppie;
6. esegue la MLP relazionale, aggiunge il bias e calcola cross-entropy.

La supervisione ausiliaria ripete matching e calcolo delle loss sui layer intermedi. Il campionamento riduce il numero di coppie valutate durante training; in inferenza si considerano invece tutte le coppie valide.

## 8. Ciclo di training e persistenza

`main` in [train.py](./train.py) costruisce dataset, loader, modello, frequency bias, matcher, criterio, optimizer, scheduler, evaluator e trainer.

AdamW usa gruppi distinti:

- parametri principali: LR `1e-4`;
- backbone: LR `3e-5`;
- `reference_points` e `sampling_offsets`: `0.1 * LR`, cioe' `1e-5`;
- frequency bias: LR principale.

In [trainer.py](./trainer.py), ogni iterazione:

1. trasferisce immagini e target necessari sul device;
2. attiva `train()` e azzera i gradienti;
3. esegue il forward e il criterio;
4. chiama `backward()` sulla loss totale;
5. applica clipping della norma dei gradienti del modello a **0.1**;
6. aggiorna i parametri con l'optimizer;
7. richiama garbage collection e svuotamento della cache CUDA.

Gli engine sono basati su MONAI/Ignite. Gli handler gestiscono StepLR a fine epoca, validation periodica, logging TensorBoard e checkpoint.

La struttura di output e':

```text
trained_weights/
  runs/
    <exp_name>_<DATA.SEED>/
      config.yaml
      <eventi TensorBoard>
      models/
        <checkpoint MONAI>
```

La directory radice dipende da `TRAIN.SAVE_PATH`. La configurazione viene copiata per un nuovo training. I checkpoint contengono `net`, `optimizer`, `scheduler`; il trainer mantiene un checkpoint periodico, mentre anche l'evaluator registra un handler di salvataggio.

Il resume carica `checkpoint['net']`, ripristina optimizer e scheduler quando non si sta facendo solo evaluation, e riallinea lo stato dell'engine. Il pretraining usa invece `checkpoint['model']`, rimuovendo/adattando alcune teste e query. I due percorsi sono mutuamente esclusivi.

## 9. Inferenza: dagli embedding al grafo

La funzione centrale e' `graph_infer` in [inference.py](./inference.py):

1. applica softmax ai logits oggetto;
2. mantiene le query la cui classe argmax non e' `0`;
3. raccoglie box, classe e confidenza degli oggetti;
4. genera tutte le coppie di oggetti distinti in entrambe le direzioni;
5. concatena gli embedding della coppia e il token relazione;
6. esegue `relation_embed`, aggiunge l'eventuale frequency bias e applica softmax;
7. restituisce le predizioni come sequenze per immagine.

Con `N` oggetti validi vengono valutate `N * (N - 1)` coppie. Le relazioni restano dirette e non includono autoarchi.

### Contratto dell'output

| Chiave | Contenuto per immagine |
|---|---|
| `node_id` | Indici delle query oggetto mantenute |
| `pred_boxes` | Box `[N, 4]` normalizzate |
| `pred_boxes_score` | Confidenze degli oggetti |
| `pred_boxes_class` | Classi convertite a base zero per la metrica oggetti |
| `all_node_pairs` | Coppie locali `[N*(N-1), 2]`, oppure `None` con meno di due oggetti |
| `all_relation` | Probabilita' `[N*(N-1), 51]`, oppure `None` |
| `pred_rels` | Coppie con il predicato foreground selezionato |
| `pred_rels_class` | ID del migliore predicato non-background |

L'evaluator usa soprattutto `all_node_pairs` e `all_relation`, non soltanto `pred_rels`.

Non e' applicato NMS in questa funzione. Il parametro `thresh=0.5` non viene usato: la selezione degli oggetti dipende dall'argmax non-background, non da una soglia di confidenza. Anche la selezione del predicato migliore ignora la classe background quando sceglie l'etichetta foreground.

## 10. Valutazione

[evaluator_sg.py](./evaluator_sg.py) esegue il modello in evaluation, richiama `graph_infer` e confronta le predizioni con i target.

### 10.1 Oggetti

`MeanBoxAP` in [metrics/boxap.py](./metrics/boxap.py) aggrega metriche COCO-style per box e classi. La metrica principale `val_AP` restituisce mAP su IoU da 0.50 a 0.95 con passo 0.05 e massimo 100 detection. Il numero di classi e' hardcoded a 150.

Le classi degli oggetti sono convertite a base zero per questa metrica. Per il scene graph l'evaluator le riporta invece alla convenzione originale.

### 10.2 Scene graph

[util/sg_recall.py](./util/sg_recall.py) confronta triplette semantiche e box dei due oggetti. Una relazione corretta richiede le classi soggetto/oggetto e il predicato corretti, oltre alla corrispondenza geometrica con soglia IoU 0.5.

Il percorso attivo usa **SGDet**, cioe' classi e box predette. Sono calcolati Recall@20, @50 e @100; il reset dei buffer introduce anche @200.

Le opzioni alterano il protocollo:

- `MULTI_PRED=False`: un solo predicato foreground per coppia;
- `MULTI_PRED=True`: piu' predicati per coppia, selezionati tra le prime 100 combinazioni per prodotto delle confidenze oggetto e relazione;
- `SORT_ONLY_BY_REL=True`: successivo ordinamento per confidenza del predicato;
- `USE_GT_FILTER=True`: filtro delle coppie in base alla sovrapposizione delle detection con box ground truth, quindi non una valutazione puramente indipendente dalle annotazioni.

Il Recall misura la quota di relazioni ground truth recuperate tra le prime K predizioni. Il mean Recall calcola risultati per predicato e li combina per ridurre il predominio delle classi frequenti.

Le statistiche vengono raccolte tra i processi con `all_gather_object`. Sono stampate e, quando disponibile, inviate a TensorBoard. Con mean Recall viene scritto un report `<nome_checkpoint>_Recall.txt` vicino al percorso di resume.

Le limitazioni del ciclo mean Recall sono rilevanti per interpretare i risultati e sono elencate sotto.

## 11. Entry point e strumenti accessori

Il percorso coerente di training/evaluation e' [train.py](./train.py). Esempi di sintassi PowerShell, da adattare a dati, device e checkpoint disponibili:

```powershell
# Training
python .\train.py --config .\configs\scene_2d.yaml --exp_name vg_run -b 2 --cuda_visible_device 0 --nproc_per_node 1

# Evaluation di un checkpoint esistente
python .\train.py --config .\configs\scene_2d.yaml --exp_name vg_eval -b 1 --cuda_visible_device 0 --nproc_per_node 1 --resume .\trained_weights\runs\vg_run_10\models\<checkpoint>.pt --eval --mR
```

Questi comandi documentano gli argomenti effettivi, ma non certificano che le anomalie descritte nella sezione 12 siano risolte.

- [batch_run_meanrecall.py](./batch_run_meanrecall.py) riutilizza `train.main` con evaluation e mean Recall attivi. Le directory e la lista esperimenti sono hardcoded; seleziona il checkpoint tramite ordinamento dei nomi, non tramite verifica del tempo di modifica.
- [run_batch_inference.py](./run_batch_inference.py) e' un prototipo non allineato all'API corrente: usa `pred_nodes`, tratta `h` come un unico tensor e contiene relazioni dummy. Non e' l'entry point affidabile del percorso descritto.
- [viusalize_obj_rels.py](./viusalize_obj_rels.py) contiene strumenti per disegnare box e analizzare relazioni, con device, percorsi e checkpoint hardcoded e chiamate da aggiornare.
- [debug_relationformer.ipynb](./debug_relationformer.ipynb) e' il notebook indicato dal README per l'esplorazione interattiva; non e' necessario al training principale.

Le dipendenze originali sono in [requirements.txt](./requirements.txt). Il [README.md](./README.md) richiede PyTorch/CUDA e compilazione degli operatori tramite [models/ops/setup.py](./models/ops/setup.py). La presenza di dipendenze e operatori nativi storici va considerata prima di tentare l'esecuzione su un nuovo ambiente.

## 12. Discrepanze e limiti osservati nel branch

Questi punti descrivono il codice esistente; non sono modifiche introdotte da questo documento.

1. **Split Visual Genome incoerente.** In [dataset_scene.py](./dataset_scene.py), con `VG_TEST=True` viene caricato il test ma usata la validation estratta dal train. Con `VG_TEST=False`, il ramo successivo usa `test_data_dicts` senza averlo inizializzato. Il commento nel YAML non descrive quindi il comportamento effettivo.
2. **Caricamento frequency bias troppo specifico.** In [datasets/sparse_targets.py](./datasets/sparse_targets.py), il caricamento ordinario richiede il percorso esatto `data/VG.pt`. Il default YAML `./data/visual_genome/VG.pt` non soddisfa tale condizione: con `LOGSOFTMAX_FREQ=False` l'embedding resta inizializzato casualmente, anche se il file esiste.
3. **Frequency bias non salvato esplicitamente.** In [trainer.py](./trainer.py) e [evaluator_sg.py](./evaluator_sg.py), il checkpoint non include il modulo separato del bias. Lo stato dell'optimizer non sostituisce il salvataggio dei suoi pesi: il resume/evaluation non ne ripristina esplicitamente il valore addestrato.
4. **Disattivazione del bias non completa.** In [train.py](./train.py), i gruppi optimizer chiamano `freq_baseline.named_parameters()` anche quando il modulo e' `None`. Inoltre, in [losses.py](./losses.py), `loss_edges` restituisce la cross-entropy soltanto nel ramo con bias presente.
5. **Mean Recall e batch multipli.** In [evaluator_sg.py](./evaluator_sg.py), il ciclo per predicato e' fuori dal ciclo sulle immagini: aggiorna i risultati solo con l'ultima immagine del batch. Il reset a inizio evaluation riguarda l'evaluator generale, non quelli per predicato.
6. **Override del filtro GT inefficace.** `--mR` in [train.py](./train.py) scrive `config.USE_GT_FILTER=False`, mentre la metrica legge `config.DATA.USE_GT_FILTER`. Il flag non disabilita quindi il filtro previsto dal YAML.
7. **Cardinalita' incoerente con il background.** In [losses.py](./losses.py), il conteggio usa l'ultima classe, mentre classificazione e inferenza usano la classe `0` come background. Non va interpretato come un conteggio corretto degli oggetti non-background.
8. **Modalita' opzionali non certificate.** `--run_mode` non viene propagato all'evaluator, che usa `sgdet`; `MODES` contiene solo `sgdet`. I percorsi focal loss e two-stage sono presenti, ma contengono assunzioni non allineate al percorso default e non devono essere considerati automaticamente utilizzabili.
9. **Configurazione parzialmente non operativa.** Clipping 0.1, costruzione AdamW e alcuni dettagli del calcolo loss sono fissati nel codice. La sola presenza di campi come `EDGE_W_WARMUP`, `LABEL_SMOOTHING` o `TRAIN.LOSSES` non implica l'applicazione di quei comportamenti nel criterio attivo.
10. **Istruzioni/script storici.** Il [README.md](./README.md) cita `run_batch_inference_eval.py`, assente dal branch, e omette argomenti oggi obbligatori del training. Gli script accessori contengono API e percorsi non aggiornati.

## 13. Sintesi

La pipeline principale e' un sistema one-stage di predizione di insiemi: **immagine -> feature multiscala -> transformer con query oggetto e token relazione -> box/classi -> predicati sulle coppie**.

Il matching ungherese lega le query agli oggetti annotati e rende possibile supervisionare anche gli archi. In training vengono campionate le coppie; in inferenza vengono valutate tutte le coppie dirette tra oggetti non-background. La valutazione combina qualita' della detection e recupero delle triplette semantiche.

Per seguire il flusso nel codice, l'ordine di lettura consigliato e': [train.py](./train.py), [dataset_scene.py](./dataset_scene.py), [models/relationformer_2D.py](./models/relationformer_2D.py), [models/deformable_detr_2D.py](./models/deformable_detr_2D.py), [losses.py](./losses.py), [trainer.py](./trainer.py), [inference.py](./inference.py), [evaluator_sg.py](./evaluator_sg.py).

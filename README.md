# Relationformer per PID2Graph (branch `pid2graph`)

Riproduzione della pipeline di *Stürmer, Graumann, Koch — "From Engineering Diagrams to Graphs:
Digitizing P&IDs with Transformers"* ([arXiv:2411.13929](https://arxiv.org/abs/2411.13929)): il
Relationformer estrae simboli (nodi) e connessioni (archi) da P&ID, a partire dal dataset
[PID2Graph](https://zenodo.org/records/14803338) nella versione **Complete**.

La descrizione dettagliata della pipeline e delle scelte implementative è in [doc/PIPELINE.md](doc/PIPELINE.md).

## Struttura

Il repository separa la parte comune a tutti i metodi (preprocessing, stitching, metriche) dai
singoli modelli, così che metodi diversi siano valutati con esattamente la stessa pipeline.

```
pid2graph/                    pacchetto condiviso, indipendente dal modello (installato con `pip install -e .`)
  graphml.py patching.py        lettura GraphML, estrazione delle patch
  dataset.py                    PIDPatchDataset + augmentation (PyTorch)
  stitching.py metrics.py       ricucitura dei grafi delle patch, metriche
  pipeline.py                   valutazione patch -> stitching -> metriche della tavola, scrittura GraphML
preprocess.py                 Complete -> patch 1500 px (overlap 50%) ridimensionate a 512 px + split per tavola
tests/                        test del pacchetto condiviso
scripts/preprocess.slurm      job SLURM di preprocessing
data/                         patch generate (condivise da tutti i metodi)
trained_weights/<metodo>/     checkpoint, per metodo
results/<metodo>/             metriche e grafi, per metodo
methods/
  relationformer/
    train.py evaluate.py        training (singola GPU o torchrun/DDP) e valutazione
    engine.py losses.py         loop di training/predizione, loss (archi non orientati)
    inference.py                output del Relationformer -> grafo di ogni patch
    configs/pid2graph.yaml      iperparametri (Tabella A1 del paper), inclusi EVAL e STITCH
    models/ util/               Relationformer (ResNet + deformable DETR + token di relazione), ops CUDA
    scripts/ tests/             setup dell'ambiente, job SLURM, test specifici
```

`pid2graph` non importa mai codice da `methods/`. Tutti i comandi vanno lanciati dalla **root del
repository**: i percorsi nelle configurazioni (`./data/...`, `./trained_weights/...`) sono relativi a essa.

### Aggiungere un nuovo metodo

1. creare `methods/<nome>/` con il proprio codice (ed eventualmente un proprio venv/requirements);
2. usare `pid2graph.dataset.PIDPatchDataset` sulle patch in `data/` già generate;
3. produrre, per ogni patch, un dict `{indice del dataset: (predizione, ground truth)}` nel formato
   descritto in [pid2graph/pipeline.py](pid2graph/pipeline.py) (box xyxy in pixel della patch, `labels`,
   `scores`, `edges` `[K, 3]`, `edge_scores`);
4. valutarlo con `pipeline.evaluate_patches` / `pipeline.evaluate_stitched` e salvare in
   `trained_weights/<nome>/` e `results/<nome>/`.

Le soglie di stitching (sezione `STITCH`) sono state tarate sui punteggi del Relationformer: per un
altro modello possono richiedere una nuova taratura, da riportare insieme ai risultati.

## Installazione

PyTorch va installato con la build CUDA adatta alla macchina (le GPU Blackwell, es. RTX 50xx,
richiedono CUDA >= 12.8):

```bash
python -m venv .venv
# Linux: source .venv/bin/activate      Windows: .\.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r methods/relationformer/requirements.txt ninja
pip install -e .                       # pacchetto condiviso pid2graph
```

Operatore di attenzione deformabile (necessario per velocità e memoria; senza estensione compilata
viene usata un'implementazione PyTorch molto più lenta):

```bash
cd methods/relationformer/models/ops
TORCH_CUDA_ARCH_LIST="8.0;8.6;9.0;12.0" python setup.py build install   # FORCE_CUDA=1 se non c'è una GPU visibile
python test.py
```

Su Windows il comando va eseguito in un prompt con l'ambiente di Visual Studio (`vcvars64.bat`).

## Utilizzo

```bash
# 1. preprocessing (split per tavola: OPEN100 solo test; Dataset PID e Synthetic 90% train/val, 10% test)
python preprocess.py --data-root /path/PID2Graph/Complete --out ./data/pid2graph_patches

# 2. training (checkpoint in trained_weights/relationformer/runs/run1)
python methods/relationformer/train.py --exp-name run1 -b 20
torchrun --nproc_per_node 4 methods/relationformer/train.py --exp-name run1 -b 20

# 3. valutazione su patch e tavole complete (risultati in results/relationformer/run1/metrics.json)
python methods/relationformer/evaluate.py --checkpoint trained_weights/relationformer/runs/run1/best.pt \
    --split test --out results/relationformer/run1 --save-graphs

# test
python -m pytest tests methods/relationformer/tests
```

Opzioni utili: `--amp bf16` (mixed precision), `--pretrain <ckpt>` (fine-tuning, come la seconda fase
del paper), `--resume <ckpt>`, `--max-iters`/`--max-samples` (debug).

### Cluster SLURM

Lanciare i job dalla root del repository; i log vengono salvati in `logs/`, che deve esistere
prima della sottomissione a SLURM.

```bash
mkdir -p logs
bash methods/relationformer/scripts/setup_env.sh                  # una volta: venv, torch, pid2graph, ops CUDA, pesi ResNet
sbatch scripts/preprocess.slurm /path/PID2Graph/Complete
sbatch methods/relationformer/scripts/check_gpu.slurm             # compila e verifica ops CUDA su A40 (oppure -p gpu_a100)
EXP=run1 sbatch methods/relationformer/scripts/train.slurm        # torchrun su tutte le GPU del nodo, auto-resume
EXP=run1 sbatch methods/relationformer/scripts/evaluate.slurm
```

Nomi dei moduli, partizioni e numero di GPU negli script vanno adattati al cluster.

## Citazioni

```bibtex
@inproceedings{stuermer2025pid2graph,
  title={From Engineering Diagrams to Graphs: Digitizing P\&IDs with Transformers},
  author={St{\"u}rmer, Jan Marius and Graumann, Marius and Koch, Tobias},
  booktitle={2025 IEEE 12th International Conference on Data Science and Advanced Analytics (DSAA)},
  year={2025}
}
@article{shit2022relationformer,
  title={Relationformer: A Unified Framework for Image-to-Graph Generation},
  author={Shit, Suprosanna and Koner, Rajat and Wittmann, Bastian and others},
  journal={arXiv preprint arXiv:2203.10202},
  year={2022}
}
```

Il codice del Relationformer è rilasciato con licenza Apache 2.0 e
deriva da [DETR](https://github.com/facebookresearch/detr) e
[Deformable-DETR](https://github.com/fundamentalvision/Deformable-DETR).

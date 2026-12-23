# Track A — SwiGLU a parità di parametri

**Stato:** esperimento H100 già svolto nella repository originale. Le copie di codice per la repository riordinata costituiscono un porting da verificare separatamente: non sono la revisione storica usata per produrre i risultati.

## Domanda e ipotesi

Sostituire il feed-forward ReLU², largo 3.072, con uno SwiGLU largo 2.048 riduce la cross entropy di validazione a parità di parametri e token? L'ipotesi è che il gate SiLU migliori la selezione delle caratteristiche. La modifica riguarda l'intero disegno FFN, inclusa la geometria delle matrici dell'ottimizzatore.

La metrica principale è la **cross entropy next-token sull'intero vocabolario**, misurata sulle 128 × 2.048 posizioni di validazione congelate. Una differenza candidato meno controllo ≤ −0,010 nats sostiene il miglioramento pratico; una differenza ≥ +0,010 indica un peggioramento pratico. Valori intermedi sono inconcludenti. Non confrontare direttamente con la loss sampled-softmax di training.

## Configurazione e confronto

- **Track:** A; entrambe le run partono da pesi casuali, seed 1337, senza checkpoint preaddestrati o token ereditati.
- **Controllo:** `baseline`, ReLU², `d_ff=3072`, PR360 prima del cooldown. [Log](../submission/runs/baseline/metrics.jsonl) · [CE](../submission/runs/baseline/validation_check.json).
- **Candidato:** `swiglu_d2048`, SwiGLU, `d_ff=2048`, stessa ricetta di confronto dichiarata nei log. [Log](../submission/runs/swiglu_d2048/metrics.jsonl) · [CE](../submission/runs/swiglu_d2048/validation_check.json).
- **Parametri registrati:** 146.496.016 totali e trainable per ciascuna configurazione; nessuna testa ausiliaria. Ogni blocco FFN passa da due matrici a tre, con larghezza ridotta. Il conteggio delle copie va verificato con i test CPU forniti.
- **Budget:** 2.999.910.400 target next-token, 18.310 aggiornamenti da 163.840 target, contesto 2.048; validazione ogni 250 aggiornamenti e al termine.
- **Dati:** le run storiche riportano il fingerprint `2d5d8bebb022b2b7b1d29259c5c4b852140409f234f2c67b5bb5ac70982d57b3`. Non assumere che coincida con il corpus dello starter più recente: confrontare metadata e hash prima di una nuova esecuzione. [Provenienza originale](https://github.com/giamm025/FDS-Project/blob/bb02657/proposals/PROPOSAL.md#data-provenance).
- **Hardware storico:** una NVIDIA H100 80 GB per run tramite Modal. I tempi registrati sono riferiti a queste run, non al nuovo porting.

## Ledger delle evidenze storiche

| Run | Modifica | Seed | Target | GPU-h trainer | CE batch 20 | Decisione |
|---|---|---:|---:|---:|---:|---|
| `baseline` | ReLU², larghezza 3.072 | 1337 | 2.999.910.400 | 2,01642 | 3,007856965 | Controllo H100 |
| `swiglu_d2048` | SwiGLU, larghezza 2.048 | 1337 | 2.999.910.400 | 2,15570 | 3,011842333 | Δ +0,003985: inconcludente |

La differenza osservata è inferiore alla soglia pratica di 0,010 nats. La scelta documentata è mantenere ReLU² come riferimento. Il confronto usa un solo seed e il set di sviluppo pubblico; non dimostra una superiorità generale.

Hash SHA256 dei checkpoint storici, come registrati nel ledger originale:

- `baseline`: `52d3d14cfed8684114f3de392d9b0c0a594befa73232dab52cefd375592275a0`
- `swiglu_d2048`: `d5734dd146cdd93209e0c4a8e01dd09e7a80dd4b93f0fe27041be4dbf5d34574`

I checkpoint non sono inclusi in questo documento o nelle copie di codice. La verifica di un checkpoint richiede il file effettivo e un confronto dei suoi hash e della configurazione; non modificare i metadati per forzarne il caricamento.

La suite zero-shot originale è riportata nei file [baseline](../submission/runs/baseline/evaluation.json) e [SwiGLU](../submission/runs/swiglu_d2048/evaluation.json). Rispettare i nomi delle metriche del protocollo: HellaSwag `acc_norm`, PIQA `acc`, ARC-Easy `acc`, ARC-Challenge `acc_norm`. La proposta originale include anche altri controlli H100: [proposta SwiGLU originale](https://github.com/giamm025/FDS-Project/blob/bb02657/proposals/PROPOSAL_SWIGLU.md).

## Codice, verifiche e riproduzione

Il porting parte dal commit `ffccfcc3d1eaf07c12100dc255ea0ef228710627` della repository riordinata. I file sono [modello](../miniple/model.py), [trainer](../miniple/train.py), [launcher](../scripts/train.sh) e [test SwiGLU](../tests/test_swiglu.py). La prima implementazione storica è nel commit [0ed31c0](https://github.com/giamm025/FDS-Project/commit/0ed31c09bcbdfe223080b53f4a764d11034ff7bf); il report originale attribuisce lo snapshot della consegna a `ebe227526730a1f17c2a6a80bfc2bafafcdb64fa`. Questi riferimenti non affermano che ogni run sia stata avviata da tale snapshot.

Il launcher mantiene ReLU² come default. Per selezionare la variante, usa le variabili d'ambiente `FFN_TYPE=swiglu` e `D_FF=2048`; gli unici argomenti inoltrati direttamente dal launcher rimangono quelli di resume. Per un resume occorre indicare la stessa configurazione FFN del checkpoint.

Prima di qualunque nuova run, eseguire i controlli CPU dello starter e `python -m unittest discover -s tests -p test_swiglu.py -v`, verificare i file congelati e la compatibilità dei checkpoint, e documentare dati e allocazione GPU. Il test copre conteggio, formula, gradienti, causalità, configurazione/checkpoint e guardie di resume; non sostituisce una verifica end-to-end CUDA. Non è stato lanciato un nuovo training.

Le analisi originali documentano overlap fra training e validazione per la coppia AdamW/controllo auditata: il limite va mantenuto nel report, senza attribuire automaticamente un conteggio specifico a questa run se non verificato. [Audit originale](https://github.com/giamm025/FDS-Project/blob/bb02657/submission/evidence/corpus/CORPUS_AUDIT.md).

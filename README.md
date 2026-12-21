# docTR: samostatny experiment

Projekt neni napojeny na ScanTailor. Pouziva Python 3.12, docTR 0.11.0 a
PyTorch 2.6.0 s CUDA 11.8; kombinace je zvolena pro GTX 1060. Instalace je
omezena na virtualni prostredi projektu:

```bash
uv sync
uv run python main.py /cesta/ke/strance.png --output vysledek.json
uv run python main.py /cesta/k/dokumentu.pdf --output vysledek.json
```

Pro spusteni odkudkoliv lze vytvorit symbolicky odkaz (neni soucasti
instalace):

```bash
ln -s /home/ased/local/Sources/ocr/030_docTR/doctr-test/doctr.sh ~/bin/bin/doctr
doctr --help
doctr /cesta/ke/strance.png --output vysledek.json
```

`doctr.sh` pouziva Python z `.venv` vytvorene pomoci `uv sync`, bez
automaticke instalace ci synchronizace. Vstup, vystup a volitelny `--config`
se vztahuji k aktualnimu pracovnimu adresari i pri spusteni pres odkaz.

Prvni spusteni stahne modely z Hugging Face do `.cache/` v tomto projektu.
Na systemech POSIX se pri prvnim pozadavku spusti sdileny lokalni server,
ktery modely nacte jednou a pouziva je pro nasledujici pozadavky.
Server skonci po 5 minutach bez prace nebo po ukonceni posledniho klienta.
Lze ho take zastavit prikazem `doctr --stop-server`; pokud jej pouziva dalsi
klient nebo probiha OCR, prikaz vrati chybu a server zustane bezet. Server
pouziva soukromy lokalni Unix socket a neposloucha v siti. Pri zmene
konfigurace je pred dalsim OCR nutne server zastavit. Na ostatnich platformach
se zachovava puvodni samostatne spousteni.

Stazene soubory modelu zustavaji v cache. Smazani cache vyvola nove stazeni.

V `config.toml` lze zmenit identifikatory modelu na jine **kompatibilni
PyTorch modely docTR na Hugging Face**: zvlast detekci a rozpoznavani.
Vychozi rozpoznavaci model je multilingual a jeho slovnik obsahuje ceske
znaky; to samo o sobe nezarucuje presnost rozpoznavani. Licenci a duveryhodnost
kazdeho dalsiho modelu je nutne overit pred pouzitim.
Model card vychozi detekce licenci neuvadi; pred dalsim pouzitim je treba ji
overit. Nektere jine modely mohou pri inicializaci stahovat dalsi vahy pres
docTR 0.11, ktery pri selhani HTTPS umi prejit na nezabezpecene HTTP.

Vychozi `device = "cuda"` vyzaduje funkcni GPU; pri chybe nedochazi k tichemu
prechodu na CPU. Pro pokusy na CPU lze nastavit `device = "cpu"`. Cesty ke
vstupu a vystupu se vztahuji k aktualnimu pracovnimu adresari; relativni
`cache_dir` se vztahuje k adresari projektu. `--config` vybere alternativni
konfiguraci. Rozpoznany text se vypise na terminal a volitelny JSON obsahuje
kompletni strukturu docTR vcetne souradnic a confidence.
JSON navic obsahuje `doctr_info` s verzi docTR a identifikatory obou modelu.

Pouzite modely:

- Detekce: https://huggingface.co/Filiphw/doctr-db-resnet50-detection-v1
- Rozpoznavani: https://huggingface.co/Felix92/doctr-torch-parseq-multilingual-v1

Na GPU s mensi pameti lze zkusit snizit `recognition_batch_size`. Tento
prototyp zatim nepredstavuje stabilni rozhrani pro integraci.

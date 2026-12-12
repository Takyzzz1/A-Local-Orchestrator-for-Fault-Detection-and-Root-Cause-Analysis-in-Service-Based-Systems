# LogRCA

á»¨ng dá»¥ng Workbench cá»¥c bá»™ há»— trá»£ Ä‘iá»u tra sá»± cá»‘ microservice tá»« snapshot JSON. Káº¿t quáº£ lÃ  á»©ng viÃªn cháº©n Ä‘oÃ¡n kÃ¨m báº±ng chá»©ng sáºµn cÃ³; khi dá»¯ liá»‡u thiáº¿u hoáº·c Ä‘á»™ tin cáº­y chÆ°a Ä‘áº¡t ngÆ°á»¡ng, á»©ng dá»¥ng nÃªu rÃµ tráº¡ng thÃ¡i chÆ°a Ä‘á»§ cháº¯c cháº¯n. Gá»£i Ã½ xá»­ lÃ½ luÃ´n cáº§n ngÆ°á»i váº­n hÃ nh xÃ¡c nháº­n.

## 1. Dá»¯ liá»‡u vÃ  huáº¥n luyá»‡n

RCAEval gá»“m 735 ca thuá»™c Online Boutique, Sock Shop vÃ  Train Ticket; bá»™ dá»¯ liá»‡u gá»‘c Ä‘Æ°á»£c cÃ´ng bá»‘ táº¡i [Zenodo record 14590730](https://zenodo.org/records/14590730). Dá»¯ liá»‡u thÃ´ khÃ´ng Ä‘Æ°á»£c phÃ¢n phá»‘i trong repository. Bá»™ `data/final_v1/` chá»‰ chá»©a metadata chia táº­p: `train.parquet`, `validate.parquet` vÃ  `cases_index.parquet`, kÃ¨m README vÃ  SHA-256. FREEZE v1 cÃ³ SHA-256 `83105469ace4b8325c0bab8afb8393abc4b985440e68d042207c47a94529c2f5`.

MÃ£ chuyá»ƒn Ä‘á»•i metadata: `python scripts/export_final_v1.py`. Lá»‡nh refit Ä‘Ã£ dÃ¹ng trong pipeline: `python scripts/run_prompt_c.py refit`. TÃ¡i láº­p Ä‘áº§y Ä‘á»§ cáº§n dá»¯ liá»‡u RCAEval gá»‘c cÃ¹ng cÃ¡c Ä‘áº§u vÃ o OOF/preregistration cá»§a Prompt Aâ€“C; cÃ¡c dá»¯ liá»‡u trung gian Ä‘Ã³ khÃ´ng cÃ³ trong gÃ³i phÃ¡t hÃ nh. KhÃ´ng cháº¡y lá»‡nh refit Ä‘á»ƒ tÃ¡i táº¡o sá»‘ liá»‡u náº¿u thiáº¿u cÃ¡c Ä‘áº§u vÃ o Ä‘Ã£ khÃ³a.

## 2. Cá»¥m Kubernetes riÃªng vÃ  dá»¯ liá»‡u thá»­

Thá»­ nghiá»‡m ká»¹ thuáº­t dÃ¹ng Hotel Reservation trÃªn kind, Prometheus, Jaeger 1.41, vÃ  Vector â†’ Loki. Trace QC khÃ´ng tiÃªm lá»—i ghi nháº­n 2.400 request, 26.240 span, Ä‘á»§ 8 dá»‹ch vá»¥ á»©ng dá»¥ng vÃ  Ä‘á»™ phá»§ dá»‹ch vá»¥ theo phÃºt trong metadata QC. Tá»‡p telemetry thÃ´ khÃ´ng Ä‘Æ°á»£c Ä‘Æ°a vÃ o repository.

**ChÆ°a cÃ³ ca pilot há»£p lá»‡ hoáº·c bá»™ test Ä‘á»™c láº­p Ä‘Æ°á»£c thu.** CÃ¡c láº§n pilot Hotel trÆ°á»›c Ä‘Ã³ dá»«ng do lá»—i hiá»‡u lá»±c tiÃªm hoáº·c thiáº¿u trace; xem `experiments/logrca-test-k8s/PILOT_RESULTS.md` vÃ  `pilot-final-20261212/PILOT_FINAL_RESULTS.md` Ä‘á»ƒ biáº¿t chi tiáº¿t. Trace QC ká»¹ thuáº­t khÃ´ng pháº£i káº¿t quáº£ Ä‘Ã¡nh giÃ¡ mÃ´ hÃ¬nh.

## 3. TiÃªm lá»—i vÃ o gá»‘c

Ká»‹ch báº£n Ä‘Äƒng kÃ½ trÆ°á»›c dÃ¹ng `stress-ng` cho CPU/MEM/DISK vÃ  `tc netem` cho DELAY/LOSS. Runner kiá»ƒm tra hiá»‡u lá»±c trong cá»­a sá»• sau tiÃªm, Ä‘á»“ng thá»i ghi vÃ  xÃ¡c minh dá»n tiáº¿n trÃ¬nh/qdisc. Káº¿ hoáº¡ch chiáº¿n dá»‹ch Hotel lÃ  5 kiá»ƒu lá»—i Ã— 5 Ä‘Ã­ch Ã— 2 láº§n láº·p; chiáº¿n dá»‹ch chÃ­nh thá»©c chÆ°a báº¯t Ä‘áº§u vÃ¬ pilot chÆ°a qua cá»•ng. KhÃ´ng cÃ³ sá»‘ cháº¥m mÃ´ hÃ¬nh nÃ o tá»« pilot.

## 4. Chia train/validate/test

`data/final_v1/` biá»ƒu diá»…n ba táº§ng: chia outer theo há»‡ thá»‘ng (3 fold), theo loáº¡i lá»—i (11 fold), rá»“i nested fit/validation vÃ  cross-fit ná»™i bá»™ theo metadata Ä‘Ã£ lÆ°u. Má»—i ca náº±m trong validation outer Ä‘Ãºng má»™t láº§n trÃªn má»—i trá»¥c. Cáº£ 735 ca RCAEval Ä‘Ã£ Ä‘Æ°á»£c dÃ¹ng cho development; danh má»¥c tá»«ng gá»i lÃ  holdout trÃ¹ng 735/735 ID, nÃªn **chÆ°a cÃ³ test Ä‘á»™c láº­p**. Hotel/Social Network lÃ  hÆ°á»›ng thu dá»¯ liá»‡u riÃªng trong tÆ°Æ¡ng lai, chÆ°a pháº£i test Ä‘Ã£ hoÃ n thÃ nh.

## Cháº¡y Workbench

Python 3.11+ Ä‘Æ°á»£c khuyáº¿n nghá»‹.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:PYTHONPATH = 'src'
python -m uvicorn logrca.api:app --host 127.0.0.1 --port 8816
```

Má»Ÿ <http://127.0.0.1:8816/v3/>. Snapshot mÃ´ phá»ng náº±m trong `demo/`; cÃ¡c tá»‡p Ä‘Ã³ chá»‰ phá»¥c vá»¥ minh há»a giao diá»‡n, khÃ´ng pháº£i dá»¯ liá»‡u benchmark.

Cháº¡y kiá»ƒm tra:

```powershell
$env:PYTHONPATH = 'src;scripts'
python -m pytest -q
```

## Giáº¥y phÃ©p vÃ  pháº¡m vi dá»¯ liá»‡u

MÃ£ nguá»“n LogRCA phÃ¡t hÃ nh theo MIT. KhÃ´ng tÃ¡i phÃ¢n phá»‘i dá»¯ liá»‡u RCAEval hoáº·c cÃ¡c bá»™ dá»¯ liá»‡u bÃªn ngoÃ i; xem `THIRD_PARTY_NOTICES.md`.

## Hạn chế đã biết

`pytest -q` đã được chạy trong gói phát hành nhưng pytest dừng ở bước thu thập với 16 `ImportError` do các module script phụ của môi trường nghiên cứu đã được lược khỏi gói phát hành (ví dụ `train_a4.py`, `fusion_logits_v2.py` và các script audit/feature). Vì vậy đây không phải kết quả “toàn bộ test đạt”; để chạy toàn bộ suite cần checkout phát triển đầy đủ cùng các đầu vào nghiên cứu tương ứng. Dữ liệu RCAEval thô và các đầu vào trung gian huấn luyện không nằm trong repository.

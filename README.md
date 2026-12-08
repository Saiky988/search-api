# VPS Search Microservice (`vps-search-api`)

Microservice tìm kiếm web thời gian thực, trích xuất nội dung trang web (RAG) và tìm kiếm ngược bằng hình ảnh (Reverse Image Search) viết bằng **Python FastAPI**, chạy trực tiếp trên Ubuntu/Debian VPS — **100% miễn phí, không cần API key trả phí**.

## Tính năng chính

| Nhóm | Endpoint | Mô tả |
| :--- | :--- | :--- |
| **Hệ thống** | `GET /health` | Kiểm tra trạng thái sống (`status`, `version`, `uptime_sec`), không yêu cầu key |
| **Hệ thống** | `GET /stats` | Thống kê cache hit-rate, rate-limiter, backend đang chạy |
| **Hệ thống** | `POST /cache/clear` | Xóa nhanh bộ nhớ đệm trong RAM |
| **Tìm kiếm Web** | `POST /search` | Tìm kiếm văn bản đa engine (`ddgs`), mặc định `vn-vi` tự fallback sang `wt-wt`, hỗ trợ lọc `site`, `filetype`, `timelimit`, `backend` |
| **Tin tức** | `POST /search/news` | Tìm kiếm tin tức mới nhất theo ngày/tuần/tháng |
| **Hình ảnh** | `POST /search/images` | Tìm ảnh theo từ khóa, kích thước, màu sắc, bố cục, loại ảnh |
| **Video** | `POST /search/videos` | Tìm video theo độ dài và độ phân giải |
| **Sách & Tài liệu** | `POST /search/books` | Tìm thông tin sách và tài liệu |
| **Bách khoa** | `POST /search/wiki` | Tra cứu tóm tắt Wikipedia chính chủ (ưu tiên `vi`, tự fallback `en`) |
| **Tổng hợp** | `POST /search/multi` | Chạy song song `text` + `news` + `images` + `videos` + `wiki` trong 1 request |
| **RAG Deep Search** | `POST /search/deep` | Tìm kiếm web rồi tự động tải và làm sạch nội dung từ top N trang để nạp cho Chatbot |
| **Đọc trang web** | `POST /extract` | Trích xuất văn bản sạch + metadata (`title`, `description`, `og_image`) từ bất kỳ URL công khai nào |
| **Reverse Image** | `POST /vision-search` | Tìm kiếm ngược bằng `image_base64` hoặc `image_url` qua chuỗi fallback **Bing Visual Search -> Google Lens -> Yandex CBIR** (hỗ trợ thêm `mode: "anime"` qua **Trace.moe**) |
| **Reverse Image** | `POST /vision-search/upload` | Biến thể upload trực tiếp `multipart/form-data` |

### Bảo mật & Độ ổn định tích hợp sẵn
- **Xác thực thời gian hằng (`hmac.compare_digest`):** Kiểm tra header `x-api-key` (hỗ trợ thêm `Authorization: Bearer <key>`).
- **Giới hạn bộ nhớ (Bounded Memory):** TTL LRU cache giới hạn `CACHE_MAX_ENTRIES` và sliding-window rate limiter giới hạn `RATE_LIMIT_MAX_BUCKETS`.
- **Chống SSRF:** `/extract` và `/vision-search` (`image_url`) tự động chặn `localhost`, IP nội bộ (`127.0.0.0/8`, `10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`, `169.254.169.254`), và các giao thức không phải `http/https`.
- **Fail-safe tuyệt đối cho Chatbot:** `/vision-search` có timeout cứng `10s`; nếu bị rate-limit hoặc lỗi mạng, API luôn trả HTTP `200` với `{"ok": false, "matches": []}` để bot tự fallback sang Vision LLM mà không crash luồng chat.

---

## Cấu trúc thư mục

```text
vps-search-api/
├── app/
│   ├── __init__.py
│   ├── cache.py                  # Bounded TTL LRU cache
│   ├── config.py                 # Đọc cấu hình từ .env với giới hạn an toàn
│   ├── schemas.py                # Pydantic v2 request/response models
│   ├── security.py               # API key auth, rate limiter, SSRF guard
│   └── services/
│       ├── __init__.py
│       ├── extractor.py          # Async webpage reader (httpx + BeautifulSoup4)
│       ├── vision_search.py      # Bing Visual / Google Lens / Yandex / Trace.moe
│       └── web_search.py         # DDGS multi-engine + Wikipedia + Multi + Deep RAG
├── deploy/
│   ├── nginx.conf.example        # Reverse proxy Nginx mẫu
│   └── vps-search-api.service    # Systemd unit file cho Ubuntu VPS
├── scripts/
│   └── setup_vps.sh              # Script cài đặt nhanh 1 lệnh trên VPS
├── tests/
│   └── test_api.py               # Bộ kiểm thử tự động (unittest + FastAPI TestClient)
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── main.py                       # FastAPI entrypoint
├── README.md
└── requirements.txt
```

---

## 1. Push dự án lên GitHub (từ máy cá nhân)

Sau khi giải nén `vps-search-api.zip`, chạy các lệnh sau trong thư mục `vps-search-api`:

```bash
cd vps-search-api
git init
git add .
git commit -m "feat: initial vps-search-api microservice"
git branch -M main
git remote add origin https://github.com/<USERNAME>/vps-search-api.git
git push -u origin main
```

> Lưu ý: Tệp `.env` đã được đưa vào `.gitignore` nên API key bí mật của bạn sẽ không bao giờ bị đẩy lên GitHub.

---

## 2. Clone và triển khai trên Ubuntu / Debian VPS

### Cách A: Chạy trực tiếp bằng Python venv + systemd (Khuyên dùng)

```bash
# 1. Cài gói nền tảng (nếu chưa có)
sudo apt update && sudo apt install -y git python3 python3-venv python3-pip

# 2. Clone repo về ~/vps-search-api
cd ~
git clone https://github.com/<USERNAME>/vps-search-api.git
cd vps-search-api

# 3. Chạy script cài đặt (tạo .venv, cài thư viện, tự sinh SEARCH_API_KEY)
chmod +x scripts/setup_vps.sh
./scripts/setup_vps.sh

# 4. Kiểm tra lại cấu hình trong .env
nano .env
```

Chạy thử nghiệm nhanh:

```bash
.venv/bin/uvicorn main:app --host 127.0.0.1 --port 8090
```

Cài đặt chạy nền tự động bằng `systemd`:

```bash
# Chỉnh lại User/WorkingDirectory trong deploy/vps-search-api.service nếu user VPS không phải "ubuntu"
sudo cp deploy/vps-search-api.service /etc/systemd/system/vps-search-api.service
sudo systemctl daemon-reload
sudo systemctl enable --now vps-search-api
sudo systemctl status vps-search-api

# Xem log realtime
journalctl -u vps-search-api -f
```

### Cách B: Chạy bằng Docker Compose

```bash
cd ~/vps-search-api
cp .env.example .env
# Sửa SEARCH_API_KEY trong .env
nano .env

docker compose up -d --build
docker compose logs -f
```

### Public ra ngoài an toàn (Cloudflare Tunnel hoặc Nginx)
- **Cloudflare Tunnel (khuyên dùng):** Trỏ hostname (vd. `search.yourdomain.com`) về `http://127.0.0.1:8090`, không cần mở port 8090 trên firewall.
- **Nginx + Certbot:** Dùng mẫu `deploy/nginx.conf.example` và cấp SSL bằng `sudo certbot --nginx -d search.yourdomain.com`.

---

## 3. Hướng dẫn gọi API (`curl`)

Đặt biến môi trường để test nhanh trên terminal:

```bash
export API_URL="http://127.0.0.1:8090"
export API_KEY="<SEARCH_API_KEY_TRONG_ENV>"
```

### Kiểm tra sức khỏe hệ thống
```bash
curl -s "$API_URL/health"
```

### Tìm kiếm web (`POST /search`)
```bash
curl -s -X POST "$API_URL/search" \
  -H "Content-Type: application/json" \
  -H "x-api-key: $API_KEY" \
  -d '{
    "query": "giá vàng SJC hôm nay",
    "max_results": 5,
    "timelimit": "d"
  }'
```

### Tìm kiếm tổng hợp (`POST /search/multi`)
```bash
curl -s -X POST "$API_URL/search/multi" \
  -H "Content-Type: application/json" \
  -H "x-api-key: $API_KEY" \
  -d '{
    "query": "FastAPI Python",
    "include": ["text", "news", "wiki"],
    "max_results": 3
  }'
```

### RAG Deep Search — Tìm + Đọc nội dung bài viết (`POST /search/deep`)
```bash
curl -s -X POST "$API_URL/search/deep" \
  -H "Content-Type: application/json" \
  -H "x-api-key: $API_KEY" \
  -d '{
    "query": "cách cấu hình Cloudflare Tunnel Ubuntu",
    "max_results": 5,
    "scrape_top": 3,
    "max_chars_per_page": 3500
  }'
```

### Trích xuất nội dung 1 URL (`POST /extract`)
```bash
curl -s -X POST "$API_URL/extract" \
  -H "Content-Type: application/json" \
  -H "x-api-key: $API_KEY" \
  -d '{
    "url": "https://fastapi.tiangolo.com/",
    "max_chars": 5000
  }'
```

### Tìm kiếm ngược bằng hình ảnh (`POST /vision-search`)
```bash
# Cách 1: Truyền URL ảnh công khai
curl -s -X POST "$API_URL/vision-search" \
  -H "Content-Type: application/json" \
  -H "x-api-key: $API_KEY" \
  -d '{
    "image_url": "https://upload.wikimedia.org/wikipedia/commons/a/a8/Tour_Eiffel_Wikimedia_Commons.jpg",
    "max_matches": 5,
    "mode": "general"
  }'

# Cách 2: Truyền Base64
IMG_B64=$(base64 -w 0 photo.jpg)
curl -s -X POST "$API_URL/vision-search" \
  -H "Content-Type: application/json" \
  -H "x-api-key: $API_KEY" \
  -d "{\"image_base64\": \"$IMG_B64\", \"mime_type\": \"image/jpeg\", \"max_matches\": 5}"

# Cách 3: Upload file trực tiếp (multipart)
curl -s -X POST "$API_URL/vision-search/upload" \
  -H "x-api-key: $API_KEY" \
  -F "file=@photo.jpg" \
  -F "max_matches=5" \
  -F "mode=general"
```

---

## 4. Tích hợp vào Chatbot (Ví dụ Node.js / TypeScript)

```ts
const SEARCH_API_URL = process.env.VPS_SEARCH_URL!;
const SEARCH_API_KEY = process.env.VPS_SEARCH_API_KEY!;

export async function searchWeb(query: string, maxResults = 5) {
  const res = await fetch(`${SEARCH_API_URL}/search`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "x-api-key": SEARCH_API_KEY,
    },
    body: JSON.stringify({ query, max_results: maxResults }),
    signal: AbortSignal.timeout(12_000),
  });
  return res.json();
}

export async function reverseImageSearch(imageBase64: string, mimeType = "image/jpeg") {
  try {
    const res = await fetch(`${SEARCH_API_URL}/vision-search`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "x-api-key": SEARCH_API_KEY,
      },
      body: JSON.stringify({ image_base64: imageBase64, mime_type: mimeType }),
      signal: AbortSignal.timeout(12_000),
    });
    const data = await res.json();
    // Nếu ok === false (rate-limit/timeout), chatbot tự động bỏ qua context và dùng Vision LLM suy luận
    return data.ok ? data : null;
  } catch {
    return null;
  }
}
```

---

## 5. Chạy kiểm thử tự động

```bash
.venv/bin/python -m unittest discover -s tests -v
```

## 6. Mẹo chống Rate-Limit trên VPS
1. **Tận dụng Cache:** Giữ `CACHE_TTL_SEC=300` (5 phút) để các câu hỏi lặp lại trả về ngay lập tức mà không gọi upstream.
2. **Dùng Proxy xoay vòng (nếu IP datacenter bị chặn):** Cấu hình `UPSTREAM_PROXY=socks5h://127.0.0.1:9050` (Tor) hoặc proxy dân cư trong `.env`, rồi khởi động lại service (`sudo systemctl restart vps-search-api`).
3. **Tắt Swagger UI khi public:** Đặt `ENABLE_DOCS=false` trong `.env` nếu bạn không muốn lộ `/docs` ra internet.

# Skin Lesion Analyzer — MK-UNet

Bài cá nhân Day 18 · Lê Thị Ly · 2A202603989. Báo cáo dựa trên notebook và artifacts hiện có; CP8-A/CP8-B chỉ audit và hoàn thiện hồ sơ, không train hay đánh giá lại test. REPORT.md là tài liệu chính duy nhất mô tả dự án. Nhật ký AI: [AI_LOG.md](AI_LOG.md). Kiểm chứng lịch sử: [CP8-A](docs/cp8-a-verification.json); trạng thái cuối và kiểm PNG: [CP8-B](docs/cp8-b-verification.json).

## 1. Ý tưởng

Ứng dụng dành cho người học thị giác máy tính muốn quan sát vùng foreground trên ảnh dermoscopy và đo diện tích vùng dự đoán. Người dùng tải ảnh, xem mask và overlay, đọc diện tích pixel và xuất mask để phân tích tiếp. Đây là prototype giáo dục/nghiên cứu, không phân loại bệnh, không xác định lành/ác tính và không dùng để chẩn đoán y khoa.

Chỉ số đánh giá chính là Dice trung bình từng ảnh trên test chưa dùng để học tham số. Chưa có bằng chứng về một ngưỡng chấp nhận chất lượng được chốt trước training; không đặt lại mục tiêu sau khi thấy test. Test hiện có đạt 0.89160512 nhưng vẫn có 8/390 ca Dice < 0.5; không thể suy ra độ chính xác của một ảnh upload từ trung bình này.

## 2. Dữ liệu (data card)

| Thuộc tính | Bằng chứng và giới hạn |
|---|---|
| Nguồn | [ISIC 2018, Task 1 Lesion Segmentation](https://challenge.isic-archive.com/landing/2018/); ảnh dermoscopy và mask có sẵn, không khai là ảnh tự chụp hoặc nhãn tự vẽ. |
| Quy mô | 2,594 cặp; train 1,815, validation 389, test 390. Đây là split processed cục bộ; chưa có bằng chứng là official challenge split. |
| Định dạng | Notebook cell 16 (đếm từ 0) audit toàn bộ ảnh RGB JPG 256×192 (W×H), mask grayscale PNG cùng kích thước, giá trị {0,255}; ghi nhận 0 lỗi định dạng. |
| Ghép nhãn | Ghép theo stem filename. Cell 13–14 xác nhận không thiếu cặp, ID duy nhất và overlap ID bằng 0 giữa ba split. |
| Chia dữ liệu | Notebook nhận sẵn thư mục processed; không chứa code tạo split, manifest đầy đủ, metadata bệnh nhân/lesion hay kiểm tra ảnh gần trùng. Không đủ bằng chứng khẳng định độc lập theo bệnh nhân/nguồn như yêu cầu lab. |
| Tiền xử lý | RGB; resize H×W=192×256 bằng bilinear cho ảnh, nearest cho mask; ToTensor [0,1], normalize mean [0.485,0.456,0.406], std [0.229,0.224,0.225]; mask >127 thành 0/1. |
| Augmentation | Chỉ train: horizontal flip p=0.5 và vertical flip p=0.5, đồng bộ ảnh–mask; val/test không augmentation. |
| Phần cá nhân | Có cấu hình loader, audit định dạng, train và tích hợp app trong hồ sơ. Chưa có nhật ký chứng minh tuyển chọn/gán thêm dữ liệu hoặc sửa nhãn; chưa xác nhận ai thực hiện từng thao tác chuẩn bị. |
| Soát nhãn | Có xem 3 cặp train và kiểm tra kỹ thuật toàn bộ dữ liệu; chưa có bằng chứng rà nội dung từng ảnh test và sửa nhãn theo RULES.md. Thời gian gán/soát nhãn không được ghi. |
| License/riêng tư | Ghi nguồn ISIC; chưa xác minh điều khoản cụ thể của bản processed và quyền phân phối ảnh, demo, notebook outputs hoặc weights. Theo phạm vi người dùng, không kiểm tra quyền công khai ảnh ở CP8-A và không coi việc đó là blocker CP8-A; không tuyên bố đã xác minh quyền phân phối. |

Không có raw dataset trong repo hoặc link tải đúng bản processed cho Coach. Để tái lập split chính xác, cần bổ sung nguồn truy cập và manifest có hash ngoài phạm vi chỉnh sửa CP8-A. Tài liệu nguồn dữ liệu: Codella và cộng sự, “Skin Lesion Analysis Toward Melanoma Detection 2018: A Challenge Hosted by ISIC” (được trang ISIC dẫn chiếu).

## 3. Model và train

Kiến trúc [MK-UNet của SLDGroup](https://github.com/SLDGroup/MK-UNet.git), BSD 3-Clause, được giữ ở `src/mkunet_network.py`: encoder–decoder 5 mức, multi-kernel inverted residual blocks, channel/spatial attention và attention gates với skip addition. Channels [16,32,64,96,160], depths [1,1,1,1,1], kernels [1,3,5], expansion 2, gag kernel 3. MK-UNet được dùng vì kiến trúc nhẹ phù hợp prototype CPU; kích thước 192×256 theo dữ liệu processed hiện có, không phải kết quả ablation. Flip ngang/dọc dùng để tăng biến thiên hướng trong train; chưa đo riêng tác động của augmentation. Input RGB 192×256, output một logits map `[p4]`; không sử dụng cả bốn output làm deep supervision. Tổng số tham số **315,566**.

Training thực tế trong [notebook Colab](notebooks/MKUNet_ISIC2018.ipynb), Tesla T4, Python 3.13.16, torch 2.14.1+cu130, torchvision 0.29.1+cu130, CUDA 13.0. Seed 42 cho Python/NumPy/torch/CUDA và generator loader; batch 8, workers 2. AdamW lr=0.0005, weight decay=0.0001; CosineAnnealingLR T_max=20, scheduler step cuối mỗi epoch. StructureLoss = weighted BCE-with-logits + weighted IoU, trọng số biên `1+5*abs(avg_pool31(mask)-mask)`. Forward dùng CUDA autocast FP16, loss FP32, GradScaler init_scale=1024, growth_interval=2000.

Lượt chính chạy từ fresh model 20 epoch, 227 batch/epoch, 4,540 successful steps, 0 skipped steps. Chỉ dùng validation Dice để chọn `best.pth` khi `val_dice > best_dice`; **best epoch 19**, validation Dice **0.88592878**, IoU **0.81358725**, loss **0.44892439**. Epoch 20 Dice 0.88556509 nên không được chọn. Log: [docs/train-log.csv](docs/train-log.csv), cấu hình: [models/config.json](models/config.json), deployment weights: [models/final.pt](models/final.pt).

Notebook ghi tổng session training 14.93 phút; tổng cột epoch_time là 687.810418 giây (~11.46 phút). Epoch timer dừng trước lưu checkpoint/CSV và phần in summary; full session bao gồm các công việc đó nên không coi hai số là cùng phạm vi đo.

![Loss, validation Dice/IoU và learning rate qua 20 epoch](docs/training_curves.png)

Lịch sử notebook có AssertionError ở cell 30: gradient Inf với scale 65536; cell 31–34 chẩn đoán FP32, giảm scale còn 1024 và retest thành công. Cell 36 và 41 khởi tạo lại trước train chính; không cộng smoke epoch vào 20 epoch. Notebook có cell clone sai đường dẫn `/content/MK-UNet`, được sửa cwd ở cell 6. Vì vậy notebook gốc không phải quy trình “Run all” sạch lỗi.

Recovered upstream commit `2fa8b230a057602539af7655203ad434bf56a5b6` chỉ xác định source import cục bộ, **không chứng minh commit training gốc**. Strict load và số tham số xác nhận tương thích. Giữ nguyên [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) và [BSD license](licenses/MK-UNet-LICENSE).

## 4. Đo trung thực

Kết quả test: Dice = 0.89160512

| Metric | Validation tại epoch 19 | Test (390 ảnh) |
|---|---:|---:|
| Dice | 0.88592878 | 0.89160512 |
| IoU | 0.81358725 | 0.82305007 |
| Precision | 0.89146603 | 0.91191568 |
| Recall | 0.91552113 | 0.90364029 |
| Accuracy | Không xuất trong val | 0.95706594 |
| Specificity | Không xuất trong val | 0.97178600 |
| StructureLoss | 0.44892439 | 0.46928713 |

Nguồn: [test JSON](docs/test_metrics.json), [test log](docs/test-metrics.txt), [390 dòng per-image](docs/test_per_image.csv). Sáu metric mean per-image tính lại từ CSV khớp JSON; đây là kiểm tra số học trên log, không chạy inference lại. `sample_index` từ 0–389 theo thứ tự JPG sorted; CSV không có filename/manifest để ánh xạ ID độc lập khỏi dataset gốc.

Cell 46–47 nạp best checkpoint và tái kiểm validation trước khi cell 49 đo test. Code train/chọn best không đọc metric test; threshold cố định 0.5 từ config, **không có sweep trên val để chứng minh đây là ngưỡng tối ưu**. Test dùng AMP FP16, không TTA. Cả validation, test và visualization đều dùng `sigmoid(logits.float()) >= 0.5` (cell 23, 24, 48, 53). Dấu `>` ở xử lý ground truth không phải toán tử threshold prediction. App cũng dùng `>= 0.5` nhưng chạy CPU FP32; chưa có phép đo test xác nhận chất lượng CPU bằng AMP.

Dice từng ảnh = (2TP+eps)/(2TP+FP+FN+eps), IoU = (TP+eps)/(TP+FP+FN+eps), eps=1e-7; precision/recall thêm eps ở mẫu số. Metric được tính theo ảnh rồi lấy trung bình đều; không gộp confusion matrix toàn dataset và không lấy trung bình không trọng số các batch. Validation cộng sum metric từng batch rồi chia số ảnh; loss nhân batch size trước cộng. Cell test xuất mean của dataframe per-image. Accuracy chịu ảnh hưởng lớn của background.

Notebook có một lượt aggregate test được lưu, sau đó cell 54–56 forward lại các ảnh đã chọn để vẽ lỗi/tốt ở batch 1; đó là xem lỗi sau đánh giá, không có code điều chỉnh model/ngưỡng sau đó. Không thể chứng minh toàn bộ lịch sử ngoài notebook hoặc độc lập bệnh nhân. Dice in trên hình lấy từ CSV batch 8, không tính lại từ mask visualization batch 1; khác biệt số học giữa batch có thể tồn tại.

![Phân phối Dice test có đuôi lỗi thấp](docs/test_dice_distribution.png)

Median Dice 0.935378; 8 ảnh <0.5, 18 ảnh [0.5,0.7), 22 ảnh [0.7,0.8), 80 ảnh [0.8,0.9), 262 ảnh ≥0.9. Không dùng biểu đồ này để chọn lại cấu hình trên test.

Ba failure cases thực tế dưới đây có ảnh gốc, GT, probability, prediction và error map **nhúng sẵn trong notebook**, cell 54 (execution count 62), “MK-UNet — Five Worst Test Cases”; xem [notebook chứa ảnh lỗi](notebooks/MKUNet_ISIC2018.ipynb). Cell 56 có toàn bộ 8 ca nặng. Repo chưa có gallery PNG lỗi riêng; đọc notebook bằng Colab/Jupyter nếu GitHub không render outputs. Không tạo lại ảnh hoặc chạy lại inference trong audit.

| Ca (sample_index) | Dice; precision; recall từ CSV | Quan sát ảnh và tác động lên app | Giả thuyết cần kiểm chứng |
|---|---|---|---|
| 285 | 4.10340581e-11; 0; 0 | GT là vùng nhỏ phía trên vết mực/thước; prediction ở vùng phía dưới, không giao GT. Pixel accuracy vẫn 0.95041913, nhưng vị trí và diện tích foreground không đáng tin. | Dấu mực có thể gây nhầm foreground; chưa làm ablation che dấu mực. |
| 382 | 0.11877649; 1; 0.06313789 | Prediction chỉ giữ mảng nhỏ nằm trong vùng GT lớn; bỏ sót phần lớn vùng nhãn, làm diện tích app thấp hơn GT. | Biên tương phản thấp có thể khiến model chỉ chọn vùng đậm; chưa kiểm chứng nguyên nhân. |
| 202 | 0.20539783; 0.11445312; 1 | Vùng GT rất nhỏ, prediction phủ rộng xung quanh; recall cao nhưng nhiều false positive, làm diện tích và bbox tăng. | Kích thước nhỏ và nền không đồng nhất có thể góp phần; chưa có nghiên cứu kiểm soát. |

Không diễn giải đặc điểm nhìn thấy như chẩn đoán. Các ca được chọn hậu kiểm theo Dice thấp nhất, không đại diện tần suất cho từng nguyên nhân trên toàn bộ dataset.

| Benchmark model-only, B=1, 1×3×192×256 | Mean ms | Median ms | P95 ms | Warmup / lần đo |
|---|---:|---:|---:|---:|
| CPU FP32, i5-8265U, WSL2, 4 threads | 75.333 | 70.080 | 92.443 | 10 / 50 |
| Tesla T4 FP32 | 19.775533 | 15.651200 | 45.837331 | 50 / 300 |
| Tesla T4 AMP FP16 | 30.999701 | 22.085793 | 78.074276 | 50 / 300 |

Nguồn: [CPU JSON](docs/cpu_benchmark.json), [50 CPU samples](docs/cpu_inference_benchmark.csv), [GPU JSON](docs/benchmark_results.json), [GPU summary CSV](docs/inference_benchmark.csv). CPU dùng perf_counter, GPU dùng CUDA events và synchronize. Đây là forward-only trên tensor synthetic, loại trừ load/preprocess/sigmoid/threshold/resize và browser. CPU và GPU khác môi trường, warmup/lần đo; không phải so sánh kiểm soát phần cứng duy nhất. GPU không lưu 300 timing riêng mỗi precision nên không thể kiểm lại phân phối gốc từ summary CSV.

Quan sát: AMP GPU chậm hơn FP32 ở lượt đo này, speedup=0.63792655×; incremental peak allocated memory giảm 14.625 xuống 8.099121 MiB. Giả thuyết overhead và kernel nhỏ cần profile để kiểm chứng, không khẳng định AMP luôn nhanh hơn. FPS là 1000/mean, không phải throughput app. Test evaluation 5.90872322 giây, 66.00410705 ảnh/giây ở batch 8 bao gồm loader/metrics, không phải latency app hoặc benchmark B=1.

## 5. App

`src/app.py` chạy Streamlit trên server local, nhận JPG/JPEG/PNG tối đa 10 MiB và 20 triệu pixel giải mã. Người dùng nhấn Analyze Image để chạy MK-UNet CPU FP32; model được cache, ảnh đổi sẽ xóa kết quả cũ. Ba panel hiển thị ảnh gốc, mask nhị phân và overlay màu mint. Slider opacity chỉ thay cách hiển thị, không chạy lại model hay thay mask.

Ứng dụng đo mọi pixel foreground trên mask đã resize nearest về ảnh gốc: diện tích pixel, tỷ lệ foreground `100*area/(H*W)`, bbox bao toàn bộ foreground với x_max/y_max exclusive. Biểu đồ phân bố foreground/background thể hiện số pixel và tỷ lệ. Không lọc connected components, không morphology; không có hiệu chuẩn mm² hay ý nghĩa mức độ bệnh.

Inference dùng 4 intra-op CPU threads và strict load state_dict với `weights_only=True`. Hiển thị riêng model-only forward latency và server analysis pipeline latency. Pipeline gồm decode, cache-miss model load, preprocess, inference, phép đo và mã hóa PNG; loại trừ truyền upload, vẽ overlay, render browser. Chưa đo full browser end-to-end. PNG export cùng kích thước ảnh gốc, background=0, foreground=255; mask rỗng có thông báo nhưng không chứng minh không có bệnh.

Demo: docs/demo/02_segmentation.png

Bằng chứng browser thực tế do người dùng cung cấp với `IMD004.png`; Codex đã xem trực tiếp cả bốn screenshot và kiểm PNG export bằng Python, không tự thao tác browser trong CP8-B:

- [Trang đầu](docs/demo/01_home.png): thông tin model và cảnh báo prototype.
- [Upload/Analyze và ba panel ở opacity 0.4](docs/demo/02_segmentation.png): original image, binary mask, segmentation overlay.
- [Measurements và distribution chart](docs/demo/03_measurements_distribution.png): biểu đồ đúng phạm vi 0–100%.
- [Opacity 0.8](docs/demo/04_opacity.png): overlay thay đổi; diện tích, tỷ lệ, bbox và latency hiển thị giữ nguyên. Người dùng xác nhận đã đổi slider và tải PNG từ ứng dụng.
- [Binary mask tải xuống](docs/demo/05_predicted_mask.png): PNG grayscale L, 768×576, chỉ có giá trị 0 và 255; đã giải mã và kiểm trực tiếp bằng Python/Pillow.

| Phép đo | UI / manual verification | PNG export (Python) |
|---|---:|---:|
| Kích thước W×H | 768×576 | 768×576 |
| Tổng pixel | 442,368 | 442,368 |
| Foreground / background | 134,073 / 308,295 | 134,073 / 308,295 |
| Foreground ratio | 30.31% | 30.3080240885% → 30.31% |
| Background ratio | 69.69% | 69.6919759115% → 69.69% |
| Bbox W×H | 429×423 px | 429×423 px |
| Bbox coordinates | x=[120,549), y=[108,531) | x=[120,549), y=[108,531) |

PNG export khớp measurements trên giao diện. Model-only latency **1013.670 ms**, server pipeline latency **1683.203 ms** trong demo; cao hơn CPU benchmark model-only mean 75.333 ms trước đó. Nguyên nhân chênh lệch chưa được xác minh; không gán cho cold start hoặc tải máy khi chưa có phép đo kiểm soát. Pipeline và model-only khác phạm vi; chưa đo browser end-to-end.

Không có ground truth của ảnh demo để đánh giá độ chính xác segmentation. Bằng chứng chỉ xác nhận luồng thao tác và tính nhất quán UI/export ở các màn hình đã chụp, không chứng minh responsive trên mọi kích thước. CP7/CP8-A ghi pending/thiếu demo là trạng thái lịch sử; CP8-B cập nhật bằng chứng thật ở trên.

## 6. Thử nghiệm thêm (tuỳ chọn)

Chưa có ablation augmentation, loss, threshold hay baseline kiến trúc trên cùng validation. Không khai báo bonus cải thiện chất lượng. Có so sánh runtime FP32/AMP trên cùng T4 ở mục 4, không thay đổi model để tối ưu theo test.

Deployment export cell 59 chỉ lưu state_dict CPU từ best model, bỏ optimizer/scheduler/scaler; giảm từ 3.948052 MiB checkpoint training xuống 1.372718 MiB (65.230506%). Cell 60 strict load vào model mới, kiểm một input synthetic với max output difference 0.0 trên runtime gốc. Đây không phải quantization hoặc bằng chứng tương đương mọi đầu vào. `models/final.pt` là bản đổi tên của `mkunet_isic2018_weights.pth`, 1,439,399 bytes; SHA-256 `3a7bbebaec8a90edb1319e0a047467d69bdc1c93c367f5143a69005074ca0684`.

## 7. Hạn chế và bước tiếp

Thiếu bằng chứng tuyển chọn/gán nhãn bổ sung cá nhân và rà từng nhãn test so với yêu cầu lab. Split không overlap ID nhưng chưa kiểm patient/lesion/near-duplicate leakage. Không có raw data, split manifest, code tiền xử lý trước processed hoặc link truy cập đúng bản dữ liệu; chưa tái lập độc lập training từ clone sạch. Không bịa lịch sử chuẩn bị để lấp thiếu sót.

Chưa pin phiên bản timm/albumentations/thop/pandas/matplotlib của Colab, chưa lưu commit training gốc, chưa bật deterministic algorithms và chưa chứng minh bitwise reproducibility. Notebook chứa cell lỗi và execution count không hoàn toàn theo thứ tự (cell 14–15); cần chạy có chọn lọc trong bản sao. Deployment weights không chứa optimizer/RNG state để resume; best/last full checkpoints không có trong repo. Chỉ có một seed, chưa có confidence interval hay đánh giá ngoài ISIC; ảnh điện thoại và điều kiện khác có thể làm giảm chất lượng.

Ghi chú source/UI và CP7 reports nói chưa đối chiếu được threshold notebook là thông tin lịch sử đã được audit CP8-A cập nhật: toán tử thực tế là `>=`. Các file đó được giữ nguyên theo giới hạn người dùng. THIRD_PARTY_NOTICES có cảnh báo lịch sử về quyền công khai; CP8-A không giải quyết và không dùng việc kiểm quyền ảnh làm blocker theo phạm vi đã chỉ định.

Bước tiếp: bổ sung manifest/nguồn processed và bằng chứng đóng góp dữ liệu, rà nhãn theo nguồn; bổ sung hướng dẫn tải dữ liệu; nếu được phép thực nghiệm mới thì dùng val chọn ngưỡng và phân tích failure hypotheses, có test độc lập mới sau khi chốt cấu hình. Không áp các thay đổi đó vào số liệu hiện tại. Người nộp cần tự hiểu, giải thích và kiểm sản phẩm theo RULES.md.

## 8. Cách chạy lại

Chạy các lệnh từ root repository, Python 3.12 cho bộ requirements CPU đã pin. README.md gốc là hướng dẫn giảng viên và được giữ nguyên. Mọi hướng dẫn dự án nằm trong báo cáo này.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.15.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m streamlit run src/app.py
python -m pytest -q
python verify.py
git diff --check
git status -sb
```

Sau khi chạy app, mở URL local Streamlit in ra (mặc định http://127.0.0.1:8501), chọn ảnh, nhấn Analyze Image, đổi opacity và tải PNG. `.streamlit/config.toml` bind loopback và tắt usage stats; inference thực hiện local, không gọi external image API. Test Dice trên dashboard là metric dataset đã lưu, không phải độ chính xác ảnh upload.

Windows: tạo venv đường dẫn ngắn ngoài repo theo README.md giảng viên; gọi python.exe trong venv đó. Phần cài mới chưa được thử trong môi trường sạch; requirements CPU không dùng để dựng training Colab GPU. App cần `models/final.pt`, `models/config.json` và `docs/test_metrics.json`, đã có cục bộ nhưng nhiều file còn untracked nên phải được người dùng đưa vào bản nộp sau khi kiểm tra.

Benchmark theo source thực tế:

```sh
python -m src.benchmark
```

Lệnh benchmark **ghi đè** `docs/cpu_benchmark.json` và `docs/cpu_inference_benchmark.csv`, không có tùy chọn output; chỉ chạy ở bản sao repo dành riêng cho đo mới. CP8-A không chạy benchmark để bảo toàn artifacts. Muốn đọc kết quả cũ, mở JSON/CSV đã dẫn ở mục 4.

Tái lập training/evaluation: mở `notebooks/MKUNet_ISIC2018.ipynb` trong Colab GPU T4 và làm trên bản sao. Mount Drive; clone upstream vào `/content/drive/MyDrive/Lab/MK-UNet`, dùng `%cd /content/drive/MyDrive/Lab/MK-UNet` thay đường dẫn `/content/MK-UNet` bị lỗi ở cell 4. Chuẩn bị đúng `Data/ISIC2018/processed/{train,val,test}/{images,masks}` (JPG/PNG stem tương ứng), 1815/389/390 cặp. Chưa có link tải bản processed chính xác nên bước này chưa thể hoàn tất từ repo đơn lẻ.

Cài môi trường GPU tương thích với phiên bản runtime đã ghi và các thư viện notebook (timm, albumentations, thop, pandas, matplotlib, tqdm). Cell `%pip install -q timm albumentations thop` không pin phiên bản. Kiểm source upstream; recovered commit chỉ là tham chiếu tương thích, không thay thế bằng chứng training commit.

Chạy cell data/model/config, dùng phiên bản hàm cuối cùng; bỏ single-batch chẩn đoán lỗi cell 30 và chuỗi smoke/debug 31–38 nếu chỉ cần lượt chính, nhưng phải áp CONFIG cuối cell 35 và định nghĩa initialize_training/train_one_epoch cell 36–37. Dựng lại loader như cell 41. Chọn RUN_NAME mới ở cell 39 khi đã có checkpoint (để tránh assert/ghi đè); `RESUME=False` cho train mới. Cell 39–42 train 20 epoch, chọn best theo val; cell 43–47 audit/reproduce val; chốt checkpoint/ngưỡng trước cell 48–50 evaluate test. Không dùng test chọn cấu hình. Cell 51–56 phân tích lỗi sau khi đo, cell 57–61 benchmark/export, cell 62–63 gom/tải artifacts. CP8-A chỉ đọc toàn bộ 64 cell, không thực hiện quy trình này.

Kết quả xuất nằm ở `outputs/MKUNet_ISIC2018_seed42_e20/`; mapping khi đưa về app: `mkunet_isic2018_weights.pth` → `models/final.pt`, `config.json` → `models/config.json`, `training_log.csv` → `docs/train-log.csv`, metric/benchmark/curves → `docs/`. Không có CLI train/evaluate dataset trong `src/`; không dùng script polyp upstream như lệnh train ISIC của dự án. Chưa bảo đảm chạy lại ra đúng tuyệt đối số cũ do các giới hạn đã nêu.

Regression gần nhất CP8-A trong repository `.venv`: `python -m pytest -q` đạt **50 passed, 2 subtests passed**, 2 FutureWarning timm có sẵn (116.55 giây); verifier tại CP8-A còn 1 lỗi thiếu demo (lịch sử). CP8-B không chạy lại regression vì source và tests không đổi; kết quả verifier cuối, SHA-256 và kiểm tra hồ sơ được lưu ở [verification report CP8-B](docs/cp8-b-verification.json). Các khoảng trống dữ liệu/tái lập trong mục 2 và 7 vẫn còn, dù demo đã bổ sung.

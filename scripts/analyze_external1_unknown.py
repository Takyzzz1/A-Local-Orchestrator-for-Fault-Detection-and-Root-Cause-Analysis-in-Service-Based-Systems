"""Describe unknown cases using stored external-1 predictions."""
import csv
from collections import Counter
from pathlib import Path

BASE=Path("runs/rcaeval-v2/name-rule-external")
DOMAIN=set("""customers-service visits-service vets-service details ratings reviews image recommender
social-graph-service compose-post-service post-storage-service user-timeline-service url-shorten-service
user-service media-service text-service user-mention-service home-timeline-service profile search geo rate
review attractions user reservation""".split())
AFFIX=set("""discovery-server registry persistence unique-id-service productpage webui
identity-api basket-api webhooks-api mobileshoppingapigw mobileshoppingagg
webshoppingagg webspa webmvc webshoppingapigw basketdata""".split())
CANDIDATE={
    "discovery-server":"service discovery","registry":"service registry","webui":"web UI",
    "identity-api":"identity endpoint","basket-api":"shopping basket endpoint",
    "mobileshoppingapigw":"API gateway","webshoppingapigw":"API gateway",
    "webspa":"browser SPA","webmvc":"browser MVC",
    "ratings":"product ratings","reviews":"product reviews","review":"reviews",
    "recommender":"recommendation feature","reservation":"reservation workflow",
    "sqldata":"SQL data storage","nosqldata":"NoSQL data storage","consul":"service discovery/control plane",
}
LABELS=("edge-api","security","business","data","messaging","support")
GROUPS=("Miền nghiệp vụ","Tiền tố hoặc hậu tố vai trò","Công nghệ","Khác")


def typology(name):
    if "memcached" in name or name in {"consul","nginx-thrift","sqldata","nosqldata"}:
        return GROUPS[2]
    if name in AFFIX:
        return GROUPS[1]
    if name in DOMAIN:
        return GROUPS[0]
    return GROUPS[3]


def cue(name):
    return "memcached cache" if "memcached" in name else CANDIDATE.get(name,"")


with (BASE/"PREDICTIONS_v1.csv").open(encoding="utf-8-sig",newline="") as file:
    unknown=[r for r in csv.DictReader(file) if r["prediction"]=="unknown"]
assert len(unknown)==55
systems=sorted({r["system"] for r in unknown})
lines=["# Phân tích 55 ca unknown của external-1","",
       "Nguồn là PREDICTIONS_v1.csv. Phân tích mô tả trên tập phát triển v2 từ dự đoán đã lưu.","",
       "## Phân bố theo hệ thống và nhãn L1","",
       "| Hệ thống | "+" | ".join(LABELS)+" | Tổng |",
       "|---|"+"---:|"*(len(LABELS)+1)]
for system in [*systems,"Tổng"]:
    selected=[r for r in unknown if system=="Tổng" or r["system"]==system]
    counts=Counter(r["label_L1"] for r in selected)
    lines.append("| "+" | ".join(map(str,[system,*[counts[k] for k in LABELS],len(selected)]))+" |")
lines.extend(["","## Dạng tên và khả năng đọc vai trò","",
    "Mỗi tên chỉ thuộc một nhóm. Thứ tự ưu tiên là công nghệ, tiền tố hoặc hậu tố vai trò, miền nghiệp vụ, rồi nhóm khác.",
    "Có thể bắt được nghĩa là tên chứa từ hoặc cụm từ đủ để gợi ý vai trò L1 để người xem kiểm tra. Các số đếm này đến từ việc đọc tên thủ công sau khi đã thấy nhãn. Chúng không đo độ đúng của v2.",
    "Không thể suy ra nghĩa là tên thiếu chỉ dấu L1 đủ đặc trưng trong phân tích này. API và service chỉ cách đóng gói. User có thể thuộc nghiệp vụ hoặc bảo mật. Nginx có thể là gateway hoặc proxy nội bộ.",
    "", "| Nhóm | Tổng | Có thể bắt được | Không thể suy ra |","|---|---:|---:|---:|"])
for label in GROUPS:
    names=[r["service"] for r in unknown if typology(r["service"])==label]
    count=sum(bool(cue(n)) for n in names)
    lines.append(f"| {label} | {len(names)} | {count} | {len(names)-count} |")
total_hints=sum(bool(cue(r["service"])) for r in unknown)
lines.append(f"| Tổng | {len(unknown)} | {total_hints} | {len(unknown)-total_hints} |")
lines.extend(["","## Kiểm kê từng tên","","Cột dấu hiệu ghi nhận xét từ việc đọc tên.","",
              "| Hệ thống | Dịch vụ | L1 | Nhóm | Dấu hiệu có thể đọc |","|---|---|---|---|---|"])
for r in sorted(unknown,key=lambda x:(typology(x["service"]),x["system"],x["service"])):
    n=r["service"]
    lines.append(f"| {r['system']} | `{n}` | {r['label_L1']} | {typology(n)} | {cue(n) or '-'} |")
(BASE/"UNKNOWN_ANALYSIS.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
print("counts",Counter((typology(r["service"]),bool(cue(r["service"]))) for r in unknown))

import hashlib
import json
from zipfile import ZipFile

import pyarrow.parquet as pq
import pytest

import rcaeval_to_parquet
from rcaeval_edge_inventory import observed


@pytest.fixture
def stream_member(tmp_path, monkeypatch):
    monkeypatch.setattr(rcaeval_to_parquet, "check_resources", lambda path: (4 * 1024**3, 4 * 1024**3))

    def stream(name, content):
        source = tmp_path / "source.zip"
        output = tmp_path / "target.parquet"
        with ZipFile(source, "w") as archive:
            archive.writestr(name, content)
        with ZipFile(source) as archive:
            validation = rcaeval_to_parquet.convert_member(archive, name, output, {"case_id": "fixture"})
        return output, validation

    return stream


def test_metric_decimal_seconds_and_untimed_rows_are_preserved(stream_member):
    output, validation = stream_member("metrics.csv", "time,service_cpu\n1708474641.0,1.25\n1708474642,2.5\n,3.5\n")
    assert validation["rows"] == 3
    assert validation["nulls"] == {"time": 1}
    assert pq.read_table(output)["time"].to_pylist() == [1708474641.0, 1708474642.0, None]


def test_nonmonotonic_metric_timestamps_fail_validation(stream_member):
    with pytest.raises(ValueError, match="Nonmonotonic timestamps"):
        stream_member("metrics.csv", "time,service_cpu\n2,0\n1,0\n")


def test_duplicate_source_timestamps_are_preserved_without_precision_loss(stream_member):
    output, validation = stream_member(
        "data.csv", "time,cpu,time\n1685371155,1,1685371737.0\n1685371156,2,1685371738.0\n",
    )
    assert validation["columns"] == ["time", "cpu", "time"]
    table = pq.read_table(output)
    assert table["time"].to_pylist() == [1685371155.0, 1685371156.0]
    assert table["time__2"].to_pylist() == [1685371737.0, 1685371738.0]


def test_observed_edges_require_same_trace_and_parent_span(stream_member):
    output, validation = stream_member(
        "traces.csv",
        "traceID,spanID,parentSpanID,serviceName,methodName,operationName,startTime,duration,statusCode\n"
        "one,parent,,front,,request,100,10,0\n"
        "one,child,parent,cart,,read,101,5,0\n"
        "two,child,parent,orders,,read,101,5,0\n",
    )
    assert validation["rows"] == 3
    assert list(observed(output)) == [("front", "cart", 1)]


def test_source_log_with_quoted_multiline_message_counts_as_one_row(stream_member):
    output, validation = stream_member(
        "logs.csv", 'timestamp,container_name,message\n100,payment,"line one\nline two"\n',
    )
    assert validation["rows"] == 1
    assert pq.read_table(output)["message"].to_pylist() == [b"line one\nline two"]


def test_header_only_trace_has_zero_rows(stream_member):
    output, validation = stream_member(
        "traces.csv", "traceID,spanID,parentSpanID,serviceName,methodName,operationName,startTime,duration,statusCode\n",
    )
    assert validation["rows"] == pq.ParquetFile(output).metadata.num_rows == 0


def test_f3_variant_retains_source_id_and_uses_canonical_fault_family(tmp_path, monkeypatch):
    archive = tmp_path / "RE3-TT.zip"
    folder = "RE3-TT/ts-route-service_f3_1/2"
    with ZipFile(archive, "w") as stream:
        stream.writestr(f"{folder}/inject_time.txt", "2")
        stream.writestr(f"{folder}/metrics.csv", "time,service_cpu\n1,0\n2,1\n3,2\n")
    monkeypatch.setitem(rcaeval_to_parquet.SOURCE_MD5, "RE3-TT", hashlib.md5(archive.read_bytes()).hexdigest())
    monkeypatch.setitem(rcaeval_to_parquet.CASE_COUNTS, "RE3", 1)
    monkeypatch.setattr(rcaeval_to_parquet, "check_resources", lambda path: (4 * 1024**3, 4 * 1024**3))
    output = tmp_path / "parquet"
    rcaeval_to_parquet.convert(archive, output)
    case = json.loads((output / "validation.json").read_text(encoding="utf-8"))["cases"][0]
    assert case["case_id"] == "re3tt_ts-route-service_f3_1_2"
    assert (case["root_service"], case["fault_type"], case["root_indicator"]) == ("ts-route-service", "f3", "f3_1")

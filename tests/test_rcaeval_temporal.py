import pyarrow as pa
import pyarrow.parquet as pq

import prepare_rcaeval_temporal as temporal


def test_post_observation_rows_cannot_change_either_width_of_input(tmp_path):
    path = tmp_path / "metrics.parquet"
    times = list(range(120, 481))
    injection = 300

    def build(late):
        values = [10 if t < injection else 15 if t < injection+60 else late for t in times]
        pq.write_table(pa.table({"time":times,"frontend_container-memory-cache":values,
                                 "case_id":["fixture"]*len(times)}),path)
        return temporal.temporal_metrics(path,"OB",injection)

    _, anchor, first, audit, cadence, _ = build(10)
    _, next_anchor, second, next_audit, _, _ = build(25)
    assert cadence == 1
    assert anchor == next_anchor
    assert audit["anchor",0] == [(120,-61)]
    for width in (15,30):
        assert first["normal",width] == second["normal",width]
        assert first["fault",width] == second["fault",width]
        assert len(audit["fault",width]) == 60//width
        assert sum(rows for rows,_ in audit["fault",width]) == 60
        assert audit["normal",width][-1][1] == -1
        assert audit["fault",width][-1][1] == 59
        assert audit["fault",width] == next_audit["fault",width]
    assert first["late",0] != second["late",0]
    assert audit["late",0][0] == (30,90)


def test_capture_duration_is_not_injection_duration():
    assert temporal.injection_duration({"inject_time_unix_s":50,"duration_minutes":24}) == (None,"missing")
    assert temporal.injection_duration({"inject_time_unix_s":50,"inject_end_time_unix_s":100}) == (50,"inject_end_time_unix_s")


def test_case_views_reference_one_graph_for_both_widths(tmp_path, monkeypatch):
    import json
    from pathlib import Path

    monkeypatch.setattr(temporal, "check_resources", lambda _: (4*1024**3,4*1024**3))
    source, prior, output = [tmp_path/name for name in ("source", "prior", "output")]
    case_dir = source/"parquet-RE1-SS"/"dataset=RE1"/"system=SS"/"case_id=fixture"
    case_dir.mkdir(parents=True)
    (source/"lofo-registration").mkdir()
    (source/"lofo-registration/PREREGISTERED_LOFO.json").write_text("{}")
    (source/"lofo-registration/SPLITS.csv").write_text("axis,held_family,case_id,partition\nsystem,SS,fixture,holdout\n")
    (source/"documented-edges.csv").write_text("system,src,dst,protocol\nSS,front-end,carts,HTTP\n")
    (source/"tt-protocol-evidence.csv").write_text("src,dst,protocol\n")
    prior.mkdir()
    temporal.base.write_json(prior/"SPEC.json",{"phase2":{},"model_outputs":{},"gnn0":""})
    (prior/"SPEC.sha256").write_text(temporal.base.digest(prior/"SPEC.json"))
    temporal.base.write_json(source/"parquet-RE1-SS/validation.json",{"cases":[{
        "dataset":"RE1","system":"SS","case_id":"fixture","inject_time_unix_s":300,"root_service":"front-end"}]})
    values=list(range(100,500))
    pq.write_table(pa.table({"time":values,"front-end_memory":[1.]*len(values),"carts_memory":[1.]*len(values)}),case_dir/"data.parquet")
    temporal.run(source,prior,output)
    case_file=next((output/"inputs").glob("*.json"))
    incident=json.loads(case_file.read_text(encoding="utf8"))
    matched=json.loads((output/"gnn1-inputs"/case_file.name).read_text(encoding="utf8"))
    assert incident["graph"] == matched["graph"] == f"graphs/{case_file.name}"
    assert list((output/"graphs").glob("*.json")) == [output/incident["graph"]]
    assert [len(incident["nodes"][0]["frames"][str(width)]) for width in (15,30)] == [4,2]
    assert not (output/"holdout-evaluation").exists()

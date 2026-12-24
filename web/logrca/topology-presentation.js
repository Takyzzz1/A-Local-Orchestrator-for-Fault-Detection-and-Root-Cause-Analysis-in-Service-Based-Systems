"use strict";

function topologyPresentation(source, prediction, typeLayers, at, hasAssessment) {
  const formal = new Set(["authoritative_metadata", "verified_dkg"]);
  const candidates = [];
  if (formal.has(source.category_source)) candidates.push([source.authoritative_type, source.category_source]);
  if (prediction?.classification_status === "accepted") candidates.push([prediction.entity_prediction, "accepted_gnn0"]);
  if (source.category_source === "documented_source_schema") candidates.push([source.authoritative_type, source.category_source]);
  const [type, categorySource] = candidates.find(([value])=>typeLayers[value]) || [null,"unresolved"];
  const telemetrySeries = source.type === "MetricSeries";
  const category = telemetrySeries ? "telemetry" : typeLayers[type] || "unresolved";
  const availability = Object.fromEntries(["metrics","logs","traces"].map(key=>[
    key, Boolean(source.signals?.[key] && (at == null || source.signals[key].first <= at))
  ]));
  availability.metadata = Boolean(source.evidence || source.reference);
  const health = prediction?.alert ? "alert" : category==="unresolved" ? "unknown" :
    prediction ? "observed" : hasAssessment && !availability.metrics ? "insufficient" : "not-evaluated";
  return {
    ...source,
    entity_id:source.id,
    original_entity_type:source.type,
    predicted_entity_type:prediction?.entity_prediction ?? null,
    predicted_confidence:prediction?.confidence ?? null,
    display_category:category,
    display_type:telemetrySeries ? "MetricSeries" : type || "Unknown",
    display_category_source:telemetrySeries ? "observed_telemetry" : categorySource,
    display_category_status:telemetrySeries ? "evidenced" : categorySource==="accepted_gnn0"?"model-derived":type?"evidenced":"unresolved",
    telemetry_availability:availability,
    health_status:health,
    layer:category,
  };
}

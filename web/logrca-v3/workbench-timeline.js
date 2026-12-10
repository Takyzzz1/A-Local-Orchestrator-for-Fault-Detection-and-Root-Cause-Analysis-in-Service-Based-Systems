// Replay the evidence actually present in a structured telemetry upload.
export function telemetryTimeline(input, trace, graph) {
  if (!input?.metrics) return [];
  const cutoff = input.observation_start;
  const frames = new Map();
  function frameAt(time) {
    if (!Number.isFinite(time)) return null;
    if (!frames.has(time)) frames.set(time, {services:new Set(),metrics:0,calls:0,spans:0,logs:0});
    return frames.get(time);
  }
  for (const row of input.metrics) {
    const frame = frameAt(row.time);
    if (!frame) continue;
    frame.services.add(row.service);
    frame.metrics++;
  }
  const firstCall = new Map();
  for (const row of input.dependencies??[]) {
    if (!(row.time < cutoff)) continue;
    const frame = frameAt(row.time);
    if (!frame) continue;
    frame.services.add(row.caller);
    frame.services.add(row.callee);
    frame.calls++;
    const key = JSON.stringify([row.caller,row.callee]);
    firstCall.set(key, Math.min(firstCall.get(key)??Infinity,row.time));
  }
  for (const edge of graph.edges) edge.firstSeen = firstCall.get(JSON.stringify([edge.src,edge.dst]));
  for (const key of ['spans','logs']) for (const row of trace[key]??[]) {
    const frame = frameAt(row.time);
    if (!frame) continue;
    if (row.service) frame.services.add(row.service);
    frame[key]++;
  }
  const vi = document.documentElement.lang==='vi';
  return [...frames].sort(([a],[b])=>a-b).map(([time,frame],i)=>{
    const relative = time-cutoff;
    const counts = [[frame.metrics,'metric'],[frame.calls,vi?'quan hệ gọi':'call relationships'],
      [frame.spans,'span'],[frame.logs,'log']];
    const services = [...frame.services];
    return {
      id:`telemetry-${i}`,time,ts:`t = ${relative>0?'+':''}${relative} s`,services,
      service:services.length===1?services[0]:`${services.length} ${vi?'dịch vụ':'services'}`,
      level:'—',type:vi?'Bằng chứng nguồn':'Source evidence',
      text:counts.filter(([count])=>count).map(([count,label])=>`${count} ${label}`).join(' · ')
    };
  });
}

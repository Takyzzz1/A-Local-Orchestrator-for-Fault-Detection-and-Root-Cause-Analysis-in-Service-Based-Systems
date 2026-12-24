export function layeredGraph(nodes,edges){
  const incoming=new Map(nodes.map(n=>[n.id,[]]));
  const outgoing=new Map(nodes.map(n=>[n.id,[]]));
  for(const {src,dst} of edges){
    if(src===dst||!outgoing.has(src)||!incoming.has(dst))continue;
    outgoing.get(src).push(dst);incoming.get(dst).push(src);
  }
  const isolated=[],layers=[],depth=new Map(),pending=new Set(),degree=new Map();
  for(const [id,inputs] of incoming){
    if(!inputs.length&&!outgoing.get(id).length){isolated.push(id);continue;}
    pending.add(id);degree.set(id,inputs.length);depth.set(id,0);
  }
  const ready=[...pending].filter(id=>degree.get(id)===0);
  // Start a remaining cycle at a deterministic node without increasing a settled level.
  while(pending.size){
    const id=ready.shift()??pending.values().next().value;
    pending.delete(id);
    const level=depth.get(id);
    (layers[level]??=[]).push(id);
    for(const child of outgoing.get(id)){
      if(!pending.has(child))continue;
      depth.set(child,Math.max(depth.get(child),level+1));
      degree.set(child,degree.get(child)-1);
      if(degree.get(child)===0)ready.push(child);
    }
  }
  for(let pass=0;pass<4;pass++){
    const forward=pass%2===0;
    const order=forward?layers:[...layers].reverse();
    const rank=new Map(layers.flatMap(group=>group.map((id,i)=>[id,(i+.5)/group.length])));
    for(const group of order){
      const bary=id=>{
        const neighbors=(forward?incoming:outgoing).get(id).filter(n=>forward?depth.get(n)<depth.get(id):depth.get(n)>depth.get(id));
        return neighbors.length?neighbors.reduce((sum,n)=>sum+rank.get(n),0)/neighbors.length:rank.get(id);
      };
      group.sort((a,b)=>bary(a)-bary(b));
      group.forEach((id,i)=>rank.set(id,(i+.5)/group.length));
    }
  }
  const width=Math.max(620,160+(layers.length-1)*185);
  const height=Math.max(240,145+Math.max(0,...layers.map(g=>g.length-1))*95);
  const positions=Object.create(null);
  for(const [level,group] of layers.entries())group.forEach((id,i)=>{
    positions[id]={x:80+185*level,y:height/2+(i-(group.length-1)/2)*95,level};
  });
  const columns=Math.max(1,Math.floor(width/155));
  isolated.forEach((id,i)=>{
    positions[id]={x:80+i%columns*155,y:(layers.length?height:75)+65+95*Math.floor(i/columns),level:null};
  });
  return {positions,width,height:isolated.length?(layers.length?height:75)+95*Math.ceil(isolated.length/columns)+50:height,
    isolatedY:isolated.length?(layers.length?height:75)+20:null};
}

export function upstreamPath(edges,root){
  const reached=new Set(root==null?[]:[root]),chosen=new Set();
  for(const id of reached){
    for(const edge of edges){
      if(edge.dst!==id||!['CALL','CALLS'].includes(String(edge.rel??edge.kind).toUpperCase())||reached.has(edge.src))continue;
      reached.add(edge.src);chosen.add(edge.id);
    }
  }
  return {nodes:reached,edges:chosen};
}

const fs=require("fs"),path=require("path");
const site=process.argv[2], cases=JSON.parse(fs.readFileSync(process.argv[3],"utf8").replace(/\bNaN\b/g,"null"));
const M=require(path.join(site,"model.js"));
const cfg=JSON.parse(fs.readFileSync(path.join(site,"model.json"),"utf8"));
const bst=JSON.parse(fs.readFileSync(path.join(site,"residual.json"),"utf8"));
const comps=M.parseComparables(fs.readFileSync(path.join(site,"recent_comparables.csv"),"utf8"));
let maxd=0,bad=0,cbad=0,cn=0;
for(const c of cases){
  const v=c.values; for(const k in v) if(v[k]===null) v[k]=NaN;
  const p=M.predict(v,cfg,bst), d=Math.abs(p-c.pred); maxd=Math.max(maxd,d); if(d>1e-4) bad++;
  if(c.comps){cn++; const [lab,rows]=M.getComparables(comps,v); const ids=rows.map(r=>r._i);
    if(lab!==c.label||JSON.stringify(ids)!==JSON.stringify(c.comps)){cbad++; if(cbad<4) console.log("comp mismatch",ids,c.comps);}}
}
console.log(`predictions ${cases.length}: max abs diff ${maxd.toExponential(2)}, >1e-4: ${bad}; comparables ${cn}: mismatches ${cbad}`);

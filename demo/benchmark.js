"use strict";

(() => {
  const labels = {equal:"Equal errors", false_flag:"5× false flag", miss:"5× miss", custom:"Custom"};
  const colors = ["#4160e6", "#028473", "#bb6310", "#8c52c5", "#ba405c", "#126582"];
  const fmt = n => n == null ? "—" : Number(n).toFixed(3);
  const percent = n => n == null ? "—" : pct(n);
  const interval = ci => ci ? ci.map(fmt).join(" to ") : "Unavailable";
  const ratio = (n,d) => d ? n/d : null;
  const clean = s => String(s).replace(/[&<>"']/g, ch => "&#" + ch.charCodeAt(0) + ";");
  const scenario = $("#scenario");
  let report, keys, selected, mode, domain, csv;

  function load(data) {
    if (data.schema !== "framecheck-3" || !["val","test","external"].includes(data.split)) throw Error();
    const entries = Object.entries(data.methods);
    if (!entries.length) throw Error();
    for (const [key,m] of entries) {
      if (!/^[a-z][a-z0-9_-]{0,47}$/i.test(key) || !/^[a-z][a-z0-9 +_-]{0,63}$/i.test(m.name)) throw Error();
      if (!m.domains.all || !m.experiments || !m.intervals) throw Error();
      for (const d of Object.values(m.domains)) {
        const n = data.split === "val" ? 101 : 1;
        for (let i=0; i<n; i++) {
          const cells = d.matrix[n===1 ? 50 : i];
          if (cells.length!==4 || !cells.every(v=>Number.isInteger(v) && v>=0) ||
              cells.reduce((a,b)=>a+b)!==d.n) throw Error();
        }
        for (const chart of ["roc","pr","risk","calibration"]) {
          if (!d[chart].every(p=>p.length>=2 && p.every(Number.isFinite))) throw Error();
        }
      }
    }
    report = data;
    const defaultOrder = ["whole","patches","grid","mixture"];
    const order = key => defaultOrder.includes(key) ? defaultOrder.indexOf(key) : 4;
    keys = entries.map(([key])=>key).sort((a,b)=>order(a)-order(b));
    selected = keys.includes("patches") ? "patches" : keys[0];
    domain = "all";
    mode = "rank";
    scenario.replaceChildren(...Object.keys(report.options.weights).map(k =>
      new Option(labels[k] || k,k)));
    if (report.options.weights.false_flag) scenario.value = "false_flag";
    $("#cutoff").value = 50;
    $("#cutoff").disabled = report.split !== "val";
    $("#restore").hidden = report === benchmarkData;
    render();
  }

  function render() {
    const policy = mode === "policy";
    const method = report.methods[selected];
    const split = report.split === "val" ? "Validation" : report.split + " · Frozen";
    const n = method.domains[domain].n;
    $("#cohort").textContent = split + " · " + n + " images · " + keys.length + " methods" +
      (policy && report.split === "val" ? " · Grouped cross-validation" : "");
    for (const b of all("#benchModes button")) pressed(b,b.value===mode);
    for (const b of all("#domains button")) {
      pressed(b,b.value===domain);
      b.disabled = !method.domains[b.value];
    }
    $("#detector").hidden = $("#domains").hidden = policy;
    $("#optimization").hidden = scenario.hidden = !policy;
    const headers = policy ? ["Method","Confidence cost","Optimized cost","Shuffled cost","Change / image","95% interval"] :
      ["Method","AUROC","AP","Accuracy","Balanced acc.","Precision","Recall","F1","Brier","ECE"];
    const cut = $("#cutoff").value;
    csv = [["split","domain","mode",policy?"scenario":"cutoff",...headers]];
    const rows = keys.map((key,i) => {
      const m = report.methods[key], d = m.domains[domain], e = m.experiments[scenario.value];
      const [tn,fp,fn,tp] = d.matrix[cut];
      const prec = ratio(tp,tp+fp), rec = ratio(tp,tp+fn);
      const balanced = rec!==null && tn+fp ? (rec+tn/(tn+fp))/2 : null;
      const values = policy ? (e.unavailable ? ["—","—","—","—","Infeasible"] :
        [number(e.confidence.cost), number(e.optimized.cost), number(e.optimized.shuffled), fmt(e.delta), interval(m.intervals[scenario.value])]) :
        [fmt(d.auroc), fmt(d.ap), percent((tn+tp)/d.n), percent(balanced), percent(prec),
          percent(rec), percent(ratio(2*tp,2*tp+fp+fn)),fmt(d.brier),fmt(d.ece)];
      csv.push([report.split,domain,mode,policy?scenario.value:cut/100,m.name,...values]);
      return '<tr class="'+(key===selected?"active":"")+'"><th scope="row"><button value="'+key+
        '" aria-pressed="'+(key===selected)+'"><i class="dot" style="--c:'+colors[i%colors.length]+'"></i>'+
        clean(m.name)+'</button></th>'+values.map(v=>"<td>"+v+"</td>").join("")+"</tr>";
    });
    $("#benchTable").innerHTML = '<table><thead><tr>'+headers.map(v=>"<th>"+v+"</th>").join("")+
      "</tr></thead><tbody>"+rows.join("")+"</tbody></table>";
    all("#benchTable button").forEach(b => b.onclick=()=>{
      selected=b.value;
      render();
      $("#benchTable button[aria-pressed=true]").focus({preventScroll:true});
    });
    if (policy) renderPolicy(method);
    else renderDetection(method,cut);
  }

  function renderDetection(method,cut) {
    const d = method.domains[domain], [tn,fp,fn,tp] = d.matrix[cut];
    $("#modelTitle").textContent = method.name;
    $("#cutLabel").textContent = (report.split==="val"?"Cutoff ":"Fixed cutoff ") + (cut/100).toFixed(2);
    $("#matrix").innerHTML = '<div class="cells">'+
      ["Genuine passed","False flags","AI passed","AI flagged"].map((label,i)=>
        "<div>"+label+"<b>"+[tn,fp,fn,tp][i]+"</b></div>").join("")+"</div>"+
      '<p class="tiny">At this cutoff · '+(fn+fp)+' errors. Always pass · '+(fn+tp)+
      ' errors. Always flag · '+(fp+tn)+' errors. Random guessing · '+(d.n/2)+' expected.</p>';
    const key = $("#curve").value;
    const [x,y,help] = {
      roc:["False positive rate","Recall","The diagonal is random ranking."],
      pr:["Recall","Precision","The dashed line shows AI prevalence."],
      risk:["Coverage","Risk","Confidence uses distance from 0.50. Lower risk is better."],
      calibration:["Mean score","Observed AI fraction","Dot size reflects sample count. Dashes show perfect calibration."]
    }[key];
    const px = v=>48+462*v, py = v=>200-180*v;
    let svg = '<svg role="img" viewBox="0 0 540 243" aria-label="'+y+' against '+x+'">';
    for(const t of [0,.25,.5,.75,1]){
      svg+='<path stroke="#e5eaf2" d="M48 '+py(t)+'H510 M'+px(t)+' 20V200"/>'+
        '<text x="40" y="'+(py(t)+4)+'" text-anchor="end">'+t+'</text>'+
        '<text x="'+px(t)+'" y="218" text-anchor="middle">'+t+'</text>';
    }
    svg+='<text x="48" y="12">'+y+'</text><text x="279" y="239" text-anchor="middle">'+x+'</text>';
    if(key!=="risk"){
      const baseline = py((fn+tp)/d.n);
      svg+='<path stroke="#81899c" stroke-dasharray="5 5" d="'+
        (key==="pr"?'M48 '+baseline+'H510':'M48 200L510 20')+'"/>';
    }
    for (const k of [...keys.filter(k=>k!==selected),selected]){
      const series = report.methods[k].domains[domain][key], color=colors[keys.indexOf(k)%colors.length];
      const active = k===selected;
      svg+='<g opacity="'+(active?1:.35)+'" stroke="'+color+'" stroke-width="'+(active?2.6:1.6)+'">';
      if(series.length){
        svg+='<polyline points="'+series.map(([a,b])=>px(a)+","+py(b)).join(" ")+'"/>';
        if(key==="calibration" || series.length===1) for (const [a,b,count] of series){
          svg+='<circle cx="'+px(a)+'" cy="'+py(b)+'" r="'+Math.min(9,2+Math.sqrt(count||1)/2)+
            '" fill="'+color+'"><title>'+fmt(a)+' / '+fmt(b)+(count?" · n="+count:"")+'</title></circle>';
        }
      }
      svg+='</g>';
    }
    $("#chart").innerHTML=svg+'</svg><p class="tiny">'+(d[key].length ? help : "This curve is undefined for this subset.")+'</p>';
    $("#benchNote").textContent = "Choose a method in the table to highlight its curve. " +
      (domain==="all" ? method.name+" · AUROC 95% group bootstrap interval "+interval(method.intervals.auroc)+". " : "") +
      "The binary cutoff updates the table and matrix only.";
  }

  function renderPolicy(method){
    const e=method.experiments[scenario.value], o=report.options;
    const container=$("#optimization");
    $("#benchNote").textContent = "Change compares optimized with confidence cost per image. Negative is cheaper. " +
      "Shuffled cost is the expected cost if we randomly reassign the same optimized decisions, keeping mandatory reviews.";
    if(e.unavailable){
      container.textContent=method.name+" · "+e.unavailable;
      return;
    }
    const [a,b]=[e.confidence,e.optimized], [fp,fn,r]=e.weights;
    const head='<div class="panel-top"><h2>'+clean(method.name)+' · Decision trade-off</h2><span>False flag × '+
      number(fp)+' · Miss × '+number(fn)+' · Review × '+number(r)+'</span></div>';
    const blocks=[["False flags","flags"],["AI passed","missed"],["Reviews","reviews"],["AI recall","recall"]];
    const str=(value,key)=>key==="recall"?percent(value):number(value);
    const cards=blocks.map(([title,key])=>'<div>'+title+'<b>'+str(a[key],key)+' <span>→</span> '+
      str(b[key],key)+'</b></div>').join("");
    const cuts = e.folds.map(c=>Number(c.t_flag));
    const message=report.split==="val" ?
      cuts.length+" folds · Flag thresholds ranged from "+fmt(Math.min(...cuts))+" to "+fmt(Math.max(...cuts))+"." :
      "Frozen cutoffs · Pass ≤ "+fmt(e.final[0])+" · Flag ≥ "+fmt(e.final[1])+".";
    const n=method.domains.all.n;
    const limits = " Fitting constraints · Reviews ≤ "+pct(o.budget)+", recall ≥ "+pct(o.min_recall)+
      (o.max_fpr<1?", false flag rate ≤ "+pct(o.max_fpr):"")+".";
    const [tn,negFlags,miss,tp]=method.domains.all.matrix["50"];
    const warning = b.reviews/n>o.budget || (b.recall!==null && b.recall<o.min_recall) ||
      b.flags>(tn+negFlags)*o.max_fpr;
    container.innerHTML=head+'<p class="tiny">Confidence → Optimized · '+n+' images</p><div class="effects">'+
      cards+'</div><p>'+message+limits+'</p><p class="tiny">Always pass costs '+number((miss+tp)*fn)+
      ' and detects zero edits. Always flag costs '+number((tn+negFlags)*fp)+' and flags every genuine image.</p>'+
      (warning?'<p class="warning">The optimized predictions fell outside at least one fitting constraint on evaluation.</p>':"");
  }

  all("#domains button").forEach(b=>b.onclick=()=>{domain=b.value;render()});
  all("#benchModes button").forEach(b=>b.onclick=()=>{mode=b.value;domain="all";render()});
  $("#curve").onchange = scenario.onchange = $("#cutoff").oninput = render;
  $("#importReport").onclick=()=>$("#loadReport").click();
  $("#restore").onclick=()=>{load(benchmarkData);$("#fileNote").hidden=true};
  $("#loadReport").onchange=async event=>{
    const file=event.target.files[0];
    if(!file) return;
    const old=report;
    const note=$("#fileNote");
    try{
      const data=JSON.parse(await file.text());
      if(!Object.keys(data.options.weights).every(k=>Object.hasOwn(labels,k))) throw Error();
      load(data);
      note.textContent="Loaded "+file.name+" locally for Benchmark Lab only.";
    }catch{
      load(old);
      note.textContent="Could not read this report. Choose website_data.json from the Python benchmark.";
    }
    note.hidden=false;
    event.target.value="";
  };
  $("#saveReport").onclick=()=>{
    const link=document.createElement("a");
    link.href=URL.createObjectURL(new Blob([csv.map(row=>row.join(",")).join("\r\n")],{type:"text/csv"}));
    link.download="framecheck-"+report.split+"-"+mode+".csv";
    link.click();
    setTimeout(()=>URL.revokeObjectURL(link.href),1000);
  };
  load(benchmarkData);
})();

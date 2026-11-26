/** Conservative image-space tracking. Never fills in missing joints. */
export class PoseFilter {
  constructor() { this.reset(); }
  reset() { this.previous = null; this.center = null; this.lastT = null; }
  update(poses, t, aspect = 1) {
    if (!Number.isFinite(t) || !Number.isFinite(aspect) || aspect <= 0) { this.reset(); return null; }
    if (this.lastT != null && (t <= this.lastT || t - this.lastT > 0.8)) this.reset();
    const valid = p => p && Number.isFinite(p.x) && Number.isFinite(p.y) && p.x > 0 && p.x < 1 && p.y > 0 && p.y < 1 && p.visibility >= 0.75 && (p.presence == null || p.presence >= 0.75);
    const candidates = (poses ?? []).filter(p => valid(p[11]) && valid(p[12])).map(p => ({p, x:(p[11].x+p[12].x)/2, y:(p[11].y+p[12].y)/2}));
    const distance = (a,b) => Math.hypot((a.x-b.x)*aspect,a.y-b.y);
    candidates.sort((a,b) => distance(a,this.center ?? {x:0.5,y:0.5})-distance(b,this.center ?? {x:0.5,y:0.5}));
    const chosen = candidates[0];
    if (!chosen || (this.center && distance(chosen,this.center)>0.25)) {
      // Expire the subject lock after a gap rather than switching immediately.
      if (this.lastT != null && t-this.lastT>0.8) this.reset();
      this.previous = null;
      return null;
    }
    const raw = chosen.p;
    const span = distance(raw[11],raw[12]);
    if (span < 0.08 || span > 0.9) { this.previous=null; return null; }
    const out = raw.map(p => valid(p) ? {...p} : null);
    // Suppress implausibly long or collapsed limbs; descendants require parents.
    for (const [a,b,min,max] of [[11,13,.15,1.5],[13,15,.15,1.5],[12,14,.15,1.5],[14,16,.15,1.5],[11,23,.35,2.5],[12,24,.35,2.5]]) {
      if (!out[a] || !out[b] || distance(out[a],out[b])/span < min || distance(out[a],out[b])/span > max) out[b]=null;
    }
    const dt=this.lastT==null ? 1 : Math.max(0,t-this.lastT);
    const alpha=1-Math.exp(-dt/0.12);
    for(let i=0;i<out.length;i++) {
      const p=out[i], old=this.previous?.[i];
      if(!p || !old) continue;
      if(distance(p,old)>span*0.65) {out[i]=null; continue;}
      p.x=old.x+alpha*(p.x-old.x); p.y=old.y+alpha*(p.y-old.y);
    }
    // Don't draw a forearm detached from a rejected elbow.
    for(const [a,b] of [[11,13],[13,15],[12,14],[14,16]]) if(!out[a]) out[b]=null;
    this.previous=out; this.center={x:chosen.x,y:chosen.y}; this.lastT=t;
    return out;
  }
}

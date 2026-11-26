import assert from 'node:assert/strict';
import {PoseFilter} from './src/pose-filter.js';
function body(x=.5) {const p=Array(33).fill(null); for(const [i,dx,y] of [[0,0,.25],[11,-.1,.4],[12,.1,.4],[13,-.14,.55],[14,.14,.55],[15,-.15,.7],[16,.15,.7]])p[i]={x:x+dx,y,visibility:.95,presence:.95};return p;}
const f=new PoseFilter();
assert.ok(f.update([body()],0)[15]);
const noisy=body(); noisy[15].visibility=.2;
assert.equal(f.update([noisy],.2)[15],null);
const jump=body();jump[13].y=.95;
assert.equal(f.update([jump],.4)[13],null);
assert.equal(f.update([jump],.4)[15],null);
f.reset();f.update([body()],0);
const next=body(.51);const smooth=f.update([next],.05);
assert.ok(smooth[11].x>.4 && smooth[11].x<.41);
assert.equal(f.update([], .2),null);
assert.equal(f.update([body(.9)],.3),null);
assert.ok(f.update([body(.6)],1.5));
console.log('pose filter checks passed');

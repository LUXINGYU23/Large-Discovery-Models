import assert from 'node:assert/strict';
import {waitForDesign, dispatchDesign} from '../tasks/minibinder/resources/harness/protein-design.mjs';

const response = jobs => ({details:{id:'design-existing',jobs},content:[]});
const pending = {status:'pending',job_id:'job-1'};
const done = {status:'completed',job_id:'job-1',design:{sequence:'ACDE'}};
const failed = {status:'failed',job_id:'job-2',error:'budget exhausted'};
const calls=[];
let polls=0;
const result=await dispatchDesign('sync','design_sequence',{request_id:'stable-label'},async (name,args)=>{
  calls.push([name,args]);
  if (name==='design_sequence') return response([pending,failed]);
  return response([++polls===2 ? done : pending,failed]);
},{sleep:async()=>{}});
assert.deepEqual(calls.map(x=>x[0]),['design_sequence','tool_status','tool_status']);
assert.equal(calls[1][1].request_id,'design-existing');
assert.equal(result.details.jobs[0].design.sequence,'ACDE');
assert.equal(result.details.jobs[1].error,'budget exhausted');

// Resuming queries the old request; it never submits another design.
await waitForDesign('tool_status',{request_id:'design-existing'},async name=>{
  assert.equal(name,'tool_status');return response([done]);
});
await assert.rejects(waitForDesign('design_binder',{},async()=>response([{status:'unknown'}])),/Unknown/);
await assert.rejects(waitForDesign('design_binder',{},async()=>response([])),/Invalid/);
const error={isError:true,details:{error:'unavailable'},content:[]};
assert.equal(await waitForDesign('design_binder',{},async()=>error),error);
const abort=new AbortController();
await assert.rejects(waitForDesign('design_binder',{},async()=>response([pending]),{
  signal:abort.signal,sleep:async()=>abort.abort()
}),{name:'AbortError'});
const immediate=response([pending]);let asyncCalls=0;
assert.equal(await dispatchDesign('async','design_binder',{request_id:'stable-label'},async()=>{
  asyncCalls++;return immediate;
},{sleep:async()=>{throw new Error('async must not poll');}}),immediate);
assert.equal(asyncCalls,1);
assert.equal(await dispatchDesign('async','tool_status',{},async()=>immediate),immediate);
assert.throws(()=>dispatchDesign('invalid','design_binder',{},()=>{}),/Invalid/);
console.log('Both design modes: waiting, immediate pending, partial failure, resume and cancellation passed');

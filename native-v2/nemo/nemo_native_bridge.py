"""NemoChonk's in-process Native v2 bridge for Studio, Desktop and HTTP."""
import codecs
import json
import uuid
import threading
import time
from collections import deque
from pathlib import Path
from wizza_engine import EngineError
from nemo_tune import select


class NativeNemo:
    def __init__(self,cfg,log_path):
        self.cfg=cfg
        self.max_context=int(cfg['max_context'])
        self.cwd=Path(__file__).resolve().parents[2]
        self.args=cfg['args']
        self.loaded=False
        self.lock=threading.Lock()
        self.live=dict(state='loading',phase='boot',gen=0,queued=0)
        self.history=deque(maxlen=40)
        self.last_done={}
        self.data={}

    def start(self,ready_timeout_s=300):
        with self.lock:
            if self.loaded:return
            self.decoder,self.tuning=select(self.cfg,self.max_context)
            self.cfg['nemo_draft']=self.decoder.draft
            self.cfg['drafter_label']='DFlash2 · adaptive' if self.decoder.draft else 'Target only'
            print('[nemo-tune]',self.cfg['drafter_label'],self.tuning,flush=True)
            cache=self.decoder.lib.nc_cache(self.decoder.p)/2**30
            dec=self.decoder
            self.data=dict(expert_cache_gib=cache,expert_slots_active=dec.slots,expert_slots_total=28*512,
                           cpu_sample_workers_max=dec.worker_count, gpu_wait_policy=dec.wait_policy,
                           native_nemo=True, nemo_tuning=self.tuning, draft_enabled=bool(dec.draft),
                           prefill_batch_size=dec.width, verification_batch_size=dec.width if dec.draft else 0,
                           kv_cells_active=self.max_context,kv_cells_max=self.max_context,
                           kv_gib=10240*self.max_context/2**30,drafter=self.cfg['drafter_label'],
                           prompt_kernels_line=f'HyperCore v2 · CUDA graphs · FP16 KV · prefill {dec.width}')
            self.loaded=True
            self.live.update(state='idle',phase=None)

    def stop(self):
        with self.lock:
            if self.loaded:
                self.decoder.close()
                self.loaded=False
                self.live.update(state='offline')

    def model_state_snapshot(self):
        live=dict(self.live,requests=list(self.history))
        if self.loaded and live.get('phase')=='prefill':
            live.update(state='reading',prompt_read=self.decoder.prefilled,
                        prompt_tokens=self.decoder.prefilled)
        return live

    def telemetry_overlay(self):
        data=dict(self.data,recent_requests=list(self.history),requests_total=self.live['gen'])
        if self.loaded:
            d=self.decoder
            hits,reads=d.hits,d.lookups
            accepted,offered=d.accepted,d.offered
            data.update(context_used=min(self.max_context,d.prefilled+self.live.get('generated',0)),
                        expert_slots_fixed=d.slots,expert_slots_extra=d.spare_slots,
                        expert_slots_active=d.slots+d.spare_slots,
                        expert_spare_mib=round(d.spare_bytes/2**20,2),
                        expert_cache_hits=hits,expert_cache_lookups=reads,
                        expert_hit_rate_pct=100*hits/reads if reads else 0.,
                        prefill_batches=d.prefill_batches,verification_batches=d.verify_batches,
                        draft_accepted=accepted,draft_offered=offered,
                        draft_window=d.current_window if d.draft else 0,
                        draft_scalar_steps=d.windows[0],
                        draft_window_histogram=d.windows[1:] if d.draft else [])
        return data

    def chat_stream(self,messages,*,max_tokens,sampling,tools=None,reasoning_effort=None,
                    enable_thinking=None,stops=None,requested_thinking_budget=None,cancel_ev=None):
        msgs=[]
        for m in messages:
            text=m.get('content','')
            if isinstance(text,list):
                if not all(p.get('type') in ('text','input_text') for p in text):
                    raise EngineError('Native Nemo requires text')
                text=''.join(p['text'] for p in text)
            msgs.append(dict(m,content=text))
        with self.lock:
            if not self.loaded:raise EngineError('Nemo is offline')
            try:
                yield from self.stream(msgs,max_tokens,sampling,reasoning_effort,enable_thinking,stops,cancel_ev,tools)
            finally:
                self.live.update(state='idle',phase=None,tok_s=None)

    def stream(self,messages,limit,params,effort,thinking,stops,cancel,tools):
        d=self.decoder
        level={'medium':'high','high':'high','max':'max','xhigh':'max'}.get(str(effort).lower(),'low')
        ids=d.encode(messages,level,tools)
        enabled=thinking is not False and str(effort).lower() not in ('none','off','false','0')
        if not enabled:ids.extend([d.v['[THINK]'],d.v['[/THINK]']])
        n=len(ids)
        if n>=self.max_context:raise EngineError('Prompt exceeds Nemo context')
        gid=self.live['gen']+1
        d.prefilled=d.accepted=d.offered=d.hits=d.lookups=d.prefill_batches=d.verify_batches=0
        self.live.update(state='generating',phase='prefill',gen=gid,prompt_total=n,prompt_read=n,
                         prompt_tokens=n,max_tokens=min(limit or self.max_context,self.max_context-n),
                         reused=0,generated=0,elapsed_s=0,tok_s=None)
        yield 'meta',dict(prompt_tokens=n,thinking_on=enabled)
        start=time.perf_counter()
        utf8=codecs.getincrementaldecoder('utf8')('replace')
        count=reasoning=0
        channel='content'
        pending=''
        stops=[s for s in (stops or []) if s]
        finish=None
        calls=[]
        chunks=[]
        for tok in d.tokens(ids,params,limit if limit and limit>0 else None,cancel):
            count+=1
            elapsed=time.perf_counter()-start
            self.live.update(phase='decode',generated=count,elapsed_s=elapsed,
                             tok_s=(count-1)/max(.001,elapsed-d.ttft))
            if tools and tok==9 and channel!='reasoning':
                if pending:yield channel,pending
                pending=''
                chunks.append([])
                continue
            if chunks:
                chunks[-1].append(tok)
                continue
            if tok in (d.v['[THINK]'],d.v['[/THINK]']):
                if pending:yield channel,pending
                pending=''
                channel='reasoning' if tok==d.v['[THINK]'] else 'content'
                continue
            text=utf8.decode(d.t.piece(tok))
            if channel=='reasoning':reasoning+=1
            if not text:continue
            if channel=='content' and stops:
                pending+=text
                cut=min((pending.index(s) for s in stops if s in pending),default=None)
                if cut is not None:
                    if cut:yield channel,pending[:cut]
                    pending=''
                    finish='stop'
                    break
                keep=max((i for s in stops for i in range(1,min(len(s),len(pending)+1)) if pending.endswith(s[:i])),default=0)
                text,pending=pending[:len(pending)-keep],pending[len(pending)-keep:]
            if text:yield channel,text
        pending+=utf8.decode(b'',final=True)
        if pending:yield channel,pending
        if chunks:
            names={tool['function']['name'] for tool in tools}
            try:
                for idx,chunk in enumerate(chunks):
                    pos=chunk.index(d.v['[ARGS]'])
                    name=d.t.decode(chunk[:pos]).strip()
                    args=d.t.decode(chunk[pos+1:]).strip()
                    if name not in names or not isinstance(json.loads(args),dict):
                        raise ValueError('Invalid tool call')
                    calls.append(dict(index=idx,id='call_'+uuid.uuid4().hex,type='function',
                                      function=dict(name=name,arguments=args)))
            except (KeyError, ValueError):
                calls=[]
                for chunk in chunks:yield 'content','[TOOL_CALLS]'+d.t.decode(chunk)
        elapsed=time.perf_counter()-start
        finish=finish or d.finish
        if calls and finish=='stop':finish='tool_calls'
        rate=round(count/max(.001,elapsed-d.ttft),2)
        pre=round(n/max(.001,d.ttft),2) if d.ttft else 0
        rec=dict(time=time.strftime('%H:%M:%S'),gen=gid,finish=finish,prompt_total=n,prompt_tokens=n,
                 prompt_read=n,reused=0,prompt_ms=round(d.ttft*1000,2),first_engine_token_s=d.ttft,
                 output_tokens=count,decode_tok_s=rate,duration_s=elapsed,reasoning_recoveries=0,
                 accepted=d.accepted,offered=d.offered,expert_cache_hits=d.hits,
                 expert_cache_lookups=d.lookups,prefill_batches=d.prefill_batches,verification_batches=d.verify_batches)
        self.last_done=rec
        self.history.appendleft(rec)
        self.data.update(last_decode_tok_s=rate,last_prefill_tok_s=pre,last_prompt_tokens=n,
                         last_decode_tokens=count,last_reused_tokens=0,last_draft_accepted=d.accepted,
                         last_draft_offered=d.offered,last_draft_accept_pct=100*d.accepted/max(1,d.offered))
        yield 'done',dict(finish_reason=finish,prompt_tokens=n,completion_tokens=count,cached_tokens=0,
                          reasoning_tokens=reasoning,reasoning_recoveries=0,tool_calls=calls)

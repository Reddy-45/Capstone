"""AEGIS Defense Lab | C2C-117. Actual server-side synthetic evaluation; no training.
Environment from GAT_Experiment notebook, cell 164 (one-based).
Adaptations: NumPy edge index until inference, adjustable observation noise.
No real-world network access or adversarial execution.
"""
import io, time, hashlib
import numpy as np
import networkx as nx

class TrustGraphDefenseEnv:

    def __init__(self, n_employees=60, budget_per_step=4, episode_len=16, seed=1, use_temporal=True):
        self.n = n_employees
        self.asset = n_employees
        self.budget_per_step = budget_per_step
        self.episode_len = episode_len
        self.seed = seed
        self.use_temporal = use_temporal
        self.rng = np.random.default_rng(seed)
        self._build_graph()
        self.reset()

    def _build_graph(self):
        rng, n = (self.rng, self.n)
        self.G = nx.DiGraph()
        self.G.add_nodes_from(range(n + 1))
        self.G.nodes[self.asset]['critical_asset'] = True
        for e in range(1, n):
            cands = np.arange(e)
            cnt = min(len(cands), int(rng.integers(1, 4)))
            targets = rng.choice(cands, size=cnt, replace=False)
            for t in targets:
                self.G.add_edge(e, int(t), trust=float(rng.uniform(0.3, 0.9)))
        self.privileged_nodes = rng.choice(np.arange(max(1, n // 3), n), size=max(2, n // 12), replace=False).tolist()
        for e in self.privileged_nodes:
            self.G.add_edge(int(e), self.asset, trust=float(rng.uniform(0.6, 0.9)))
        self.base_awareness = rng.uniform(0.25, 0.85, n).astype(np.float32)
        self.base_experience = rng.uniform(0.2, 0.9, n).astype(np.float32)
        self.privilege_level = rng.uniform(0.0, 1.0, n).astype(np.float32)
        self.privilege_level[self.privileged_nodes] = rng.uniform(0.8, 1.0, len(self.privileged_nodes)).astype(np.float32)
        self.degrees = np.array([self.G.degree(i) for i in range(n)], dtype=np.float32)
        self.normalized_degrees = self.degrees / max(float(self.degrees.max()), 1.0)
        dists = nx.single_source_shortest_path_length(self.G.to_undirected(), self.asset)
        self.distances = np.array([dists.get(i, n) / n for i in range(n)], dtype=np.float32)
        emp_edges = [(u, v) for u, v in self.G.edges() if u < n and v < n]
        if emp_edges:
            arr = np.asarray(emp_edges, dtype=np.int64)
            self.edge_index = arr.T.copy()
        else:
            self.edge_index = np.empty((2, 0), dtype=np.int64)
        self.path_scores = np.zeros(n, dtype=np.float32)
        for e in range(n):
            best = 0.0
            for path in nx.all_simple_paths(self.G, e, self.asset, cutoff=4):
                p = 1.0
                for u, v in zip(path[:-1], path[1:]):
                    p *= self.G[u][v]['trust']
                best = max(best, p)
            self.path_scores[e] = best
        if self.path_scores.max() > 0:
            self.path_scores /= self.path_scores.max()

    def vulnerability(self, e):
        i = int(e)
        raw = 0.4 * (1.0 - self.awareness[i]) + 0.2 * self.stress[i] + 0.2 * (1.0 - self.base_experience[i]) + 0.2 * self.fatigue[i]
        return float(np.clip(raw, 0.02, 0.98))

    def vulnerabilities(self):
        return np.array([self.vulnerability(i) for i in range(self.n)], dtype=np.float32)

    def _features(self):
        return np.column_stack([self.vulnerabilities(), self.privilege_level, self.normalized_degrees, self.distances, np.minimum(self.recent_interventions / 4.0, 1.0)]).astype(np.float32)

    def reset(self):
        self.t = 0
        self.awareness = self.base_awareness.copy()
        self.stress = np.full(self.n, 0.25, dtype=np.float32)
        self.fatigue = np.full(self.n, 0.2, dtype=np.float32)
        self.recent_interventions = np.zeros(self.n, dtype=np.float32)
        return self._features()

    def step(self, action_employee_indices):
        risk_before = float(np.sum(self.vulnerabilities() * (0.2 + self.path_scores)))
        chosen = list(dict.fromkeys((int(i) for i in action_employee_indices if 0 <= int(i) < self.n)))[:self.budget_per_step]
        self.recent_interventions *= 0.75
        for e in chosen:
            self.awareness[e] = min(0.98, self.awareness[e] + 0.22)
            if self.use_temporal:
                self.stress[e] = max(0.05, self.stress[e] - 0.22)
                self.fatigue[e] = max(0.05, self.fatigue[e] - 0.2)
            self.recent_interventions[e] += 1.0
        self.t += 1
        if self.use_temporal:
            self.stress = np.clip(self.stress + self.rng.uniform(0.015, 0.045, self.n), 0.0, 1.0).astype(np.float32)
            self.fatigue = np.clip(self.fatigue + self.rng.uniform(0.01, 0.035, self.n), 0.0, 1.0).astype(np.float32)
        risk_after = float(np.sum(self.vulnerabilities() * (0.2 + self.path_scores)))
        return (self._features(), float(risk_before - risk_after), self.t >= self.episode_len, {})

class DemoEnv(TrustGraphDefenseEnv):
    def __init__(self, seed, sigma):
        self.sigma = sigma
        super().__init__(seed=seed, use_temporal=True)

    def _features(self):
        noisy = np.clip(self.vulnerabilities() + self.rng.normal(0,self.sigma,self.n), .02,.98)
        return np.column_stack([noisy,self.privilege_level,self.normalized_degrees,self.distances,np.minimum(self.recent_interventions/4,1),self.stress,self.fatigue]).astype(np.float32)

    def risk(self):
        return float(np.sum(self.vulnerabilities() * (.2+self.path_scores)))


def load_model(blob):
    # Only owner-verified tensor-only state dictionaries, no legacy full-object loading.
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.nn import GATConv
    N_FEATURES,HIDDEN_DIM,N_HEADS=7,32,4
    class GATDQN(nn.Module):
    
        def __init__(self, n_employees=60):
            super().__init__()
            self.gat1 = GATConv(N_FEATURES, HIDDEN_DIM, heads=N_HEADS, concat=True)
            self.gat2 = GATConv(HIDDEN_DIM * N_HEADS, 4, heads=4, concat=True)
            self.q_head = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
    
        def forward(self, x, edge_index):
            h = F.elu(self.gat1(x, edge_index))
            h = F.elu(self.gat2(h, edge_index))
            ge = h.mean(dim=0, keepdim=True).expand(h.size(0), -1)
            return self.q_head(torch.cat([h, ge], dim=-1)).squeeze(-1)
    sd = torch.load(io.BytesIO(blob),map_location='cpu',weights_only=True)
    if not isinstance(sd, dict) or not sd or not all(isinstance(k,str) and isinstance(v,torch.Tensor) and torch.isfinite(v).all().item() for k,v in sd.items()):
        raise ValueError('Expected a finite tensor-only state dictionary.')
    m=GATDQN(); m.load_state_dict(sd,strict=True); m.eval()
    with torch.inference_mode():
        q=m(torch.zeros((60,7)),torch.tensor([[1,2],[0,1]],dtype=torch.long))
    if q.shape != (60,) or not torch.isfinite(q).all().item():
        raise ValueError('Model forward check failed.')
    return m


def choose(policy,obs,env,model=None):
    if policy=='No intervention': return []
    if policy=='Observed vulnerability': score=obs[:,0]
    elif policy=='Graph-aware reference':
        # Uses only observed degree, distance and vulnerability; not privileged path weights.
        # A simple graph-informed heuristic, not the formal CP4 marginal-risk algorithm.
        score=obs[:,0]*(.2+obs[:,2]+1/(1+60*obs[:,3]))
    elif policy=='GAT-DQN':
        if model is None: raise ValueError('Load your trained tensor-only checkpoint first.')
        import torch
        with torch.inference_mode():
            score=model(torch.as_tensor(obs),torch.as_tensor(env.edge_index,dtype=torch.long)).cpu().numpy()
        if not np.isfinite(score).all(): raise ValueError('Non-finite inference output.')
    else: raise ValueError('Unknown policy')
    return np.argsort(-score,kind='stable')[:4].tolist()

class Run:
    def __init__(self,seed,sigma,policy,episodes,model=None):
        self.seed,self.sigma,self.policy,self.episodes,self.model=seed,sigma,policy,episodes,model
        self.running=False; self.completed=0; self.rows=[]; self.summaries=[]; self.last=[]; self.error=None
        self.setup()
    def setup(self):
        seed=self.seed+self.completed
        self.envs=[DemoEnv(seed,self.sigma) for _ in range(3)]
        self.obs=[e.reset() for e in self.envs]
        self.hist=[[e.risk()] for e in self.envs]
        self.last=[]; self.t=0; self.pos=nx.spring_layout(self.envs[0].G,seed=42,iterations=45)
    def advance(self):
        if self.completed>=self.episodes: self.running=False; return
        if self.t==16: self.setup()
        policies=[self.policy,'Observed vulnerability','No intervention']
        for i,(p,e) in enumerate(zip(policies,self.envs)):
            picks=choose(p,self.obs[i],e,self.model)
            self.obs[i],reward,done,_=e.step(picks)
            self.hist[i].append(e.risk())
            if i==0: self.last=picks; selected_reward=reward
        self.t+=1
        vals=[h[-1] for h in self.hist]
        self.rows.append(dict(episode=self.completed+1,seed=self.seed+self.completed,decision=self.t,policy=self.policy,noise=self.sigma,selected_nodes=';'.join(map(str,self.last)),reward=selected_reward,selected_risk=vals[0],heuristic_risk=vals[1],no_intervention_risk=vals[2]))
        if self.t==16:
            self.summaries.append(dict(episode=self.completed+1,selected_return=self.hist[0][0]-vals[0],heuristic_return=self.hist[1][0]-vals[1],no_intervention_return=self.hist[2][0]-vals[2]))
            self.completed+=1
            if self.completed==self.episodes: self.running=False



# Presentation-only analytics: no policy calls, random draws, or extra episodes.
# All charts use the currently displayed simulation state or existing event records.
def live_analytics(r):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from collections import Counter

    # Display bands only; these are not calibrated security classifications.
    v = r.envs[0].vulnerabilities()
    bands = [int(np.count_nonzero(v < .30)),
             int(np.count_nonzero((v >= .30) & (v < .60))),
             int(np.count_nonzero(v >= .60))]
    c = {'cyan':'#38bdf8','mint':'#2dd4a3','amber':'#fbb454',
         'red':'#fb7185','slate':'#a2afbf','bg':'#101c2d','grid':'#263b52'}
    def style(fig, height=300):
        fig.update_layout(template='plotly_dark', height=height,
            margin=dict(l=12,r=12,t=14,b=12), paper_bgcolor=c['bg'],
            plot_bgcolor=c['bg'], font=dict(color='#e6f4ff',size=12),
            legend=dict(orientation='h',y=-.18),
            uirevision=f'{r.seed}-{r.completed}-{r.policy}')
        fig.update_xaxes(gridcolor=c['grid'],zerolinecolor=c['grid'])
        fig.update_yaxes(gridcolor=c['grid'],zerolinecolor=c['grid'])
        return fig

    donut=go.Figure(go.Pie(labels=['Low (< 0.30)','Moderate (0.30–<0.60)','High (≥ 0.60)'],
        values=bands,hole=.72,sort=False,direction='clockwise',
        marker=dict(colors=[c['mint'],c['amber'],c['red']],line=dict(color=c['bg'],width=2)),
        textinfo='label+value',textposition='inside',hovertemplate='%{label}<br>%{value} employees (%{percent})<extra></extra>'))
    donut.add_annotation(text=f'<b>{len(v)}</b><br>employees',x=.5,y=.5,showarrow=False,font=dict(size=21))
    style(donut,310); donut.update_layout(showlegend=False,margin=dict(l=15,r=15,t=12,b=12))

    # Each episode has its own return; never connect across episode resets.
    h=np.asarray(r.hist[0],dtype=float)
    x=list(range(1,len(h))); rewards=(h[:-1]-h[1:]).tolist(); returns=(h[0]-h[1:]).tolist()
    reward=make_subplots(specs=[[{'secondary_y':True}]])
    reward.add_trace(go.Bar(x=x,y=rewards,name='Step reward',marker_color=[c['mint'] if z>=0 else c['red'] for z in rewards],hovertemplate='Decision %{x}<br>Reward %{y:+.4f}<extra></extra>'),secondary_y=False)
    reward.add_trace(go.Scatter(x=[0]+x,y=[0.]+returns,name='Cumulative return',mode='lines+markers',line=dict(color=c['cyan'],width=3),hovertemplate='Decision %{x}<br>Return %{y:+.4f}<extra></extra>'),secondary_y=True)
    style(reward,310); reward.update_xaxes(title_text='Decision',range=[0,16],dtick=4)
    reward.update_yaxes(title_text='Step reward',secondary_y=False)
    reward.update_yaxes(title_text='Episode return',secondary_y=True,showgrid=False)

    # Intervention counts from the actual active run, including completed episodes.
    counts=Counter(int(i) for row in r.rows for i in row['selected_nodes'].split(';') if i)
    ranked=sorted(counts.items(),key=lambda item:(-item[1],item[0]))[:10]
    freq=go.Figure(go.Bar(x=[n for i,n in ranked],y=[f'E{i:02d}' for i,n in ranked],orientation='h',marker_color=c['cyan'],text=[n for i,n in ranked],textposition='auto',hovertemplate='%{y}<br>%{x} selections<extra></extra>'))
    style(freq,310); freq.update_yaxes(autorange='reversed');freq.update_xaxes(title_text='Selection count',rangemode='tozero',dtick=1)
    if not ranked: freq.add_annotation(text='No interventions recorded yet',xref='paper',yref='paper',x=.5,y=.5,showarrow=False)

    ep=go.Figure()
    for key,name,color in [('selected_return',r.policy,c['cyan']),('heuristic_return','Observed heuristic',c['amber']),('no_intervention_return','No intervention',c['slate'])]:
        ep.add_bar(x=[str(a['episode']) for a in r.summaries],y=[a[key] for a in r.summaries],name=name,marker_color=color,hovertemplate='Episode %{x}<br>Return %{y:+.4f}<extra></extra>')
    style(ep,310);ep.update_layout(barmode='group');ep.update_xaxes(title_text='Completed episode',type='category');ep.update_yaxes(title_text='Return (higher is better)')
    if not r.summaries: ep.add_annotation(text='Appears after the first complete episode',xref='paper',yref='paper',x=.5,y=.5,showarrow=False)

    # Compare initial and current risk on the displayed episode for each policy.
    risk=go.Figure()
    names=[r.policy,'Observed heuristic','No intervention']
    risk.add_bar(x=['Selected','Heuristic','No intervention'],y=[a[0] for a in r.hist],name='Initial risk',marker_color=c['slate'])
    risk.add_bar(x=['Selected','Heuristic','No intervention'],y=[a[-1] for a in r.hist],name='Current risk',marker_color=[c['cyan'],c['amber'],c['slate']],customdata=names,hovertemplate='%{customdata}<br>Current risk %{y:.4f}<extra></extra>')
    style(risk,290);risk.update_layout(barmode='group');risk.update_yaxes(title_text='Weighted risk',rangemode='tozero')
    # The plots never feed evaluator-only state back into the decision policy.
    return {'distribution':donut,'reward':reward,'frequency':freq,'episodes':ep,'risk':risk}, bands, sum(counts.values()), len(counts)


def main():
    import streamlit as st
    import pandas as pd
    import plotly.graph_objects as go
    st.set_page_config(page_title='AEGIS • Defense Lab',layout='wide',page_icon='🛡️')
    st.markdown("""<style>
    .block-container{max-width:1560px;padding-top:5rem;padding-bottom:2rem} [data-testid="stMetric"]{background:#122238;border:1px solid #294258;border-radius:12px;padding:14px;color:#e6f4ff} [data-testid="stMetric"] *{color:#e6f4ff!important} h1{letter-spacing:-.035em} .stButton button{border-radius:8px} </style>""",unsafe_allow_html=True)
    st.title('AEGIS | Adaptive Engine for Graph-based Intelligent Security')
    st.caption('Observe. Learn. Adapt. Defend.')
    st.markdown('**Adversary Emulation Coverage Against the Untested Technique Space**')
    st.caption('Server-side Python evaluation • Synthetic organizations only • Not a real attack detector or technique-coverage measurement')
    if 'model' not in st.session_state: st.session_state.model=None; st.session_state.model_label='Not loaded'
    with st.sidebar:
        st.header('Experiment configuration')
        seed=st.number_input('First scenario seed',1,999999,42)
        sigma=st.slider('Observation noise σ',0.,.5,.15,.05)
        episodes=st.slider('Episode limit',1,20,3)
        own=st.checkbox('I confirm this is my own verified tensor-only checkpoint')
        f=st.file_uploader('Import state_dict (.pth)',type=['pth','pt'],help='Use a recovered tensor-only CP4 checkpoint; never upload a legacy full model.')
        if st.button('Validate & load model',disabled=not (own and f)):
            try:
                blob=f.getvalue()
                if len(blob)>5_000_000: raise ValueError('Checkpoint exceeds 5 MB limit.')
                st.session_state.model=load_model(blob)
                st.session_state.model_label=f'{f.name} · SHA256 {hashlib.sha256(blob).hexdigest()[:12]}'
                st.success('Strict tensor and forward check passed. Not full parity verification.')
            except Exception as ex: st.error(str(ex)); st.session_state.model=None; st.session_state.model_label='Not loaded'
        if st.button('Unload model'):
            st.session_state.model=None; st.session_state.model_label='Not loaded'
        st.caption(st.session_state.model_label)
        policies=['Graph-aware reference','Observed vulnerability','No intervention']+(['GAT-DQN'] if st.session_state.model is not None else [])
        policy=st.selectbox('Defense policy',policies)
        st.caption('Graph-aware reference is a simple observable-feature heuristic, not a trained model.')
        show_analytics=st.checkbox('Show live analytics',value=True,help='Turn off additional charts on slower devices. The simulation is unchanged.')
        st.info('Settings are applied when you click New run. Existing runs retain their original configuration.')
    if 'run' not in st.session_state:
        st.session_state.run=Run(int(seed),sigma,policy,episodes,st.session_state.model)
    live, evidence, method=st.tabs(['Live operations','Research evidence','Method & limitations'])
    with live:
        if st.button('New run / apply settings',type='primary'):
            st.session_state.run=Run(int(seed),sigma,policy,episodes,st.session_state.model)
        @st.fragment(run_every=.8)
        def console():
            r=st.session_state.run
            a,b,c=st.columns(3)
            start=a.button('START / RESUME',disabled=bool(r.error) or r.running or r.completed>=r.episodes,use_container_width=True)
            stop=b.button('STOP / PAUSE',disabled=not r.running,use_container_width=True)
            step=c.button('STEP ONCE',disabled=bool(r.error) or r.running or r.completed>=r.episodes,use_container_width=True)
            if start: r.running=True
            if stop: r.running=False
            if (r.running or step) and r.completed<r.episodes:
                try: r.advance()
                except Exception as ex: r.running=False; r.error=str(ex)
            if r.error: st.error(r.error + ' — create a new run before continuing.')
            status='ERROR — NEW RUN REQUIRED' if r.error else 'COMPLETE' if r.completed>=r.episodes else 'RUNNING' if r.running else 'PAUSED / READY'
            st.caption(f'{status}  |  {r.policy}  |  σ = {r.sigma:.2f}  |  First seed {r.seed}  |  Last dashboard refresh {time.strftime("%H:%M:%S")}')
            st.progress((r.completed*16+(r.t if r.t<16 else 0))/(r.episodes*16))
            m=st.columns(5)
            m[0].metric('Episodes complete',f'{r.completed} / {r.episodes}')
            m[1].metric('Decision',f'{r.t} / 16')
            m[2].metric('Weighted risk',f'{r.hist[0][-1]:.3f}')
            m[3].metric('Episode return',f'{r.hist[0][0]-r.hist[0][-1]:+.3f}')
            m[4].metric('Selected nodes',len(r.last))
            left,right=st.columns([1.2,1])
            with left:
                st.subheader('Organizational trust network')
                e=r.envs[0]; pos=r.pos; ex=[];ey=[]
                for u,v in e.G.edges:
                    ex.extend([pos[u][0],pos[v][0],None]);ey.extend([pos[u][1],pos[v][1],None])
                fig=go.Figure(go.Scatter(x=ex,y=ey,mode='lines',line=dict(color='#53677e',width=.7),hoverinfo='skip',showlegend=False))
                vul=e.vulnerabilities()
                fig.add_trace(go.Scatter(x=[pos[i][0] for i in range(60)],y=[pos[i][1] for i in range(60)],mode='markers',marker=dict(size=[15 if i in r.last else 10 for i in range(60)],color=vul,colorscale=[[0,'#27c59a'],[.5,'#f8c456'],[1,'#ec6377']],cmin=0,cmax=1,showscale=True,colorbar=dict(title='Vulnerability'),line=dict(color=['#f8fbff' if i in r.last else '#142235' for i in range(60)],width=[2.5 if i in r.last else .8 for i in range(60)])),text=[f'Employee {i} | true simulated vulnerability {vul[i]:.3f}' for i in range(60)],hovertemplate='%{text}<extra></extra>',name='Employees'))
                fig.add_trace(go.Scatter(x=[pos[60][0]],y=[pos[60][1]],mode='markers+text',marker=dict(symbol='diamond',size=24,color='#38bdf8'),text=['ASSET'],textposition='top center',name='Critical asset'))
                fig.update_layout(template='plotly_dark',height=430,margin=dict(l=0,r=0,t=0,b=0),xaxis=dict(visible=False),yaxis=dict(visible=False),showlegend=False,paper_bgcolor='#101c2d',plot_bgcolor='#101c2d')
                st.plotly_chart(fig,use_container_width=True,key='network_chart')
                st.caption('Node color: evaluator-only simulated vulnerability. White outline: last intervention. Asset: cyan diamond. Edges: trust relationships.')
            with right:
                st.subheader('Matched scenario risk trajectories')
                f2=go.Figure()
                for h,name,color in zip(r.hist,['Selected: '+r.policy,'Observed heuristic','No intervention'],['#38bdf8','#fbb454','#a2afbf']):
                    f2.add_scatter(x=list(range(len(h))),y=h,mode='lines+markers',name=name,line=dict(color=color,width=3))
                f2.update_layout(template='plotly_dark',height=430,margin=dict(l=10,r=10,t=10,b=10),xaxis_title='Decision',yaxis_title='Weighted risk (lower is better)',legend=dict(orientation='h',y=-.3),paper_bgcolor='#101c2d',plot_bgcolor='#101c2d')
                f2.update_xaxes(range=[0,16],dtick=4)
                st.plotly_chart(f2,use_container_width=True,key='risk_chart')
                st.caption('Same graph seed and aligned observation/drift draws across policies. Fresh illustrative evaluation, not CP4 statistical evidence.')
            if show_analytics:
                st.divider()
                st.subheader('Live defense analytics')
                st.caption('Computed from this run only · evaluator-side analytics · not real attack prevention or formal CP4 results')
                charts,bands,slots,unique=live_analytics(r)
                initial,current=r.hist[0][0],r.hist[0][-1]
                reduction=initial-current
                pct=100*reduction/initial if initial else None
                k=st.columns(4)
                k[0].metric('Initial risk',f'{initial:.3f}')
                k[1].metric('Net risk reduction',f'{reduction:+.3f}',f'{pct:+.1f}% of initial risk' if pct is not None else None)
                k[2].metric('Interventions in run',slots)
                k[3].metric('Distinct employee IDs',unique,help='IDs are local to each scenario; repeated IDs across graphs do not imply the same person.')
                aa,bb=st.columns(2)
                with aa:
                    st.markdown('**Current vulnerability distribution**')
                    st.plotly_chart(charts['distribution'],use_container_width=True,key='analytics_donut',config={'displayModeBar':False})
                    st.caption(f'Low: {bands[0]} · Moderate: {bands[1]} · High: {bands[2]}. Display bands, not calibrated risk categories.')
                with bb:
                    st.markdown('**Reward and cumulative return**')
                    st.plotly_chart(charts['reward'],use_container_width=True,key='analytics_reward',config={'displayModeBar':False})
                    st.caption('Green/red bars: positive/negative step reward. Cyan line: current episode return (right axis).')
                aa,bb=st.columns(2)
                with aa:
                    st.markdown('**Initial vs current weighted risk**')
                    st.plotly_chart(charts['risk'],use_container_width=True,key='analytics_risk',config={'displayModeBar':False})
                with bb:
                    st.markdown('**Most frequently selected employee IDs**')
                    st.plotly_chart(charts['frequency'],use_container_width=True,key='analytics_frequency',config={'displayModeBar':False})
                    st.caption('Counts across the run; IDs are scenario-local, not persistent employee identities.')
                st.markdown('**Completed episode performance**')
                st.plotly_chart(charts['episodes'],use_container_width=True,key='analytics_episodes',config={'displayModeBar':False})
                st.caption('Higher return is better. Negative values mean weighted risk increased.')
            st.subheader('Intervention event log')
            if r.rows:
                df=pd.DataFrame(r.rows); st.dataframe(df.tail(8),use_container_width=True,hide_index=True)
                st.download_button('Export full evaluation trace (CSV)',df.to_csv(index=False),'AEGIS_live_trace.csv','text/csv')
            else: st.info('Start or step to generate live events.')
            if r.summaries:
                st.subheader('Completed episode returns'); st.dataframe(pd.DataFrame(r.summaries),hide_index=True,use_container_width=True)
        console()
    with evidence:
        st.subheader('Historical Colab benchmark — saved outputs, not this live run')
        cols=st.columns(3); cols[0].metric('GAT-DQN mean return','0.3291');cols[1].metric('Noisy heuristic','0.1568');cols[2].metric('Paired p-value','0.0012')
        st.bar_chart(pd.DataFrame({'Policy':['GAT-DQN','Observed heuristic'],'Mean return':[.3291,.1568]}).set_index('Policy'))
        st.write('10 trained models × 300 training episodes; 20 held-out synthetic graphs. Graph-level historical paired test. Not evidence of actual attack prevention.')
        st.warning('Seven-feature pilot advantage did not replicate across five seeds (p = 0.2326). Stronger baseline, noise robustness and independent simulated compromise evaluation remain pending verification.')
    with method:
        st.subheader('Architecture and evaluation boundary')
        st.code('60 × 7 observations + graph edges → GAT(4 × 32) → GAT(4 × 4) → mean pool + concatenate → Q-head(32→64→32→1) → top 4 interventions',language=None)
        st.write('Vulnerability = 0.4(1 − awareness) + 0.2 stress + 0.2(1 − experience) + 0.2 fatigue, clipped to [0.02,0.98]. Reward = risk before − risk after full transition. 16 decisions per episode.')
        st.write('This app uses the canonical notebook dynamics, with configurable observation noise and NumPy edge storage. It performs evaluation, not weight updates or autonomous training. No external target, real employee data, or attack execution is involved.')
        st.write('Scope: graph-based defensive resource allocation; no measured MITRE ATT&CK technique coverage. Checkpoint loader checks structure and finite outputs; provenance and full model parity require separate evidence.')

if __name__=='__main__': main()

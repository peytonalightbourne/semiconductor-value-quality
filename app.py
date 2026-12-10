from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title='Semiconductor Value & Quality', page_icon='📊', layout='wide')
NUM = ['market_cap','total_assets','gross_profit','book_equity','operating_cash_flow','capital_expenditure','revenue','operating_income','prior_revenue','prior_operating_income']
META = ['ticker','name','industry','fiscal_year_end','prior_fiscal_year_end','snapshot_date','financial_currency','quote_currency','data_status']
METRICS = ['GPA','BM','FCF_yield','op_margin','margin_change']
RANK_METRICS = ['GPA','BM','FCF_yield','margin_change']
LABELS = {'GPA':'Gross profitability / assets','BM':'Book-to-market','FCF_yield':'Free cash flow yield','op_margin':'Operating margin','margin_change':'Operating margin change','score':'Composite score'}
DEFAULT_WEIGHTS = dict(zip(RANK_METRICS,[30,25,25,20]))

def ratio(a,b):
    return a / b.where(b > 0)

def calculate(raw):
    d=raw.copy()
    for c in NUM:
        d[c]=pd.to_numeric(d[c],errors='coerce').replace([np.inf,-np.inf],np.nan)
    d['GPA']=100*ratio(d.gross_profit,d.total_assets)
    d['BM']=100*ratio(d.book_equity,d.market_cap)
    d['FCF']=d.operating_cash_flow-d.capital_expenditure.abs()
    d['FCF_yield']=100*ratio(d.FCF,d.market_cap)
    d['op_margin']=100*ratio(d.operating_income,d.revenue)
    d['prior_margin']=100*ratio(d.prior_operating_income,d.prior_revenue)
    d['margin_change']=d.op_margin-d.prior_margin
    age=(pd.to_datetime(d.snapshot_date,errors='coerce')-pd.to_datetime(d.fiscal_year_end,errors='coerce')).dt.days
    prior_age=(pd.to_datetime(d.fiscal_year_end,errors='coerce')-pd.to_datetime(d.prior_fiscal_year_end,errors='coerce')).dt.days
    d['eligible']=(d[METRICS].notna().all(axis=1)&d.financial_currency.eq('USD')&d.quote_currency.eq('USD')&age.between(0,550)&prior_age.between(250,450)&d.market_cap.gt(0))
    return d

def rank_peers(d,weights):
    d=d.copy()
    for m in RANK_METRICS:
        # Ties share average percentile; higher is better.
        d[m+'_rank']=d[m].rank(pct=True,method='average')*100
    total=sum(weights.values())
    d['score']=sum(d[m+'_rank']*w for m,w in weights.items())/total if total>0 else np.nan
    return d

def screen(d,gpa,bm,fcf,margin,trend,score):
    d=d.copy()
    gates={'Profitability':d.GPA.ge(gpa),'Valuation':d.BM.ge(bm)&d.BM.gt(0),'Free cash flow':d.FCF_yield.ge(fcf)&d.FCF_yield.gt(0),'Operating margin':d.op_margin.ge(margin)&d.op_margin.gt(0),'Margin trend':d.margin_change.ge(trend),'Composite rank':d.score.ge(score)}
    d['passes']=sum(x.astype(int) for x in gates.values())
    d['status']=np.where(d.passes.eq(len(gates)),'BUY candidate','Not selected')
    d['unmet criteria']=['; '.join(k for k,v in gates.items() if not v.iloc[i]) or 'All passed' for i in range(len(d))]
    return d.sort_values(['score','FCF_yield','ticker'],ascending=[False,False,True])

@st.cache_data
def load(path,modified):
    d=pd.read_csv(path,dtype={'ticker':str})
    missing=set(NUM+META)-set(d.columns)
    if missing: raise ValueError('Missing columns: '+', '.join(sorted(missing)))
    return d.drop_duplicates('ticker').reset_index(drop=True)

st.title('Semiconductor Value & Quality Analyzer')
st.caption('ACCT 3343 | Long-side equity research | Annual financial statements + snapshot market capitalization (USD)')
st.write('Find businesses combining productive assets, attractive book valuation, cash generation and improving operating economics. A BUY label means a research candidate, not a guaranteed return.')
path=Path(__file__).with_name('universe.csv')
try:
    raw=load(str(path),path.stat().st_mtime)
except Exception as e:
    st.error(f'Unable to load universe.csv: {e}. Run the supplied Colab notebook and upload the generated CSV beside app.py.')
    st.stop()
if raw.empty:
    st.error('The CSV is empty. Rerun data collection.'); st.stop()
d=calculate(raw)
st.sidebar.header('Screening criteria')
min_cap=st.sidebar.number_input('Minimum market cap ($ millions)',min_value=0.,value=100.,step=100.)
gpa=st.sidebar.slider('Minimum gross profitability (%)',-20.,80.,10.,1.)
bm=st.sidebar.slider('Minimum book-to-market (%)',0.,200.,15.,5.)
fcf=st.sidebar.slider('Minimum free cash flow yield (%)',0.,30.,2.,0.5)
margin=st.sidebar.slider('Minimum operating margin (%)',0.,50.,5.,1.)
trend=st.sidebar.slider('Minimum margin change (percentage points)',-30.,30.,-3.,1.)
score=st.sidebar.slider('Minimum composite score (0–100)',0.,100.,60.,5.)
with st.sidebar.expander('Customize ranking weights'):
    weights={m:st.slider(LABELS[m]+' weight',0,100,DEFAULT_WEIGHTS[m],5,key=m) for m in RANK_METRICS}
    st.caption('Weights are normalized by their sum. Peer ranks are recomputed after the size filter.')
if sum(weights.values())==0:
    st.warning('Set at least one ranking weight above zero.'); st.stop()
peers=d[d.eligible & d.market_cap.ge(min_cap*1e6)].copy()
ranked=rank_peers(peers,weights)
results=screen(ranked,gpa,bm,fcf,margin,trend,score)
buys=results[results.status.eq('BUY candidate')]
cols=st.columns(4)
cols[0].metric('Universe records',len(d)); cols[1].metric('Complete financial data',int(d.eligible.sum()))
cols[2].metric('Companies screened',len(peers)); cols[3].metric('BUY candidates',len(buys))
st.caption('Financial data collected: '+', '.join(sorted(d.snapshot_date.dropna().astype(str).unique()))+' | Source: Yahoo Finance via yfinance | Industry: Yahoo US region, Semiconductors')
if len(peers)<5: st.warning('Fewer than five complete peers under these settings. Relative ranks are less informative; conclusions should be treated cautiously.')
if peers.empty: st.warning('No eligible companies. Lower the market-cap filter or rebuild the dataset; see Data coverage below.')

def format_table(x):
    y=x[['ticker','name','market_cap']+METRICS+['score','passes','status','unmet criteria']].copy()
    y['market_cap']/=1e6
    y=y.rename(columns={'market_cap':'Market cap ($M)','GPA':'GPA (%)','BM':'B/M (%)','FCF_yield':'FCF yield (%)','op_margin':'Op. margin (%)','margin_change':'Margin change (pp)','score':'Score /100','passes':'Gates passed'})
    return y.round(2)

st.subheader('Ranked BUY candidates')
if buys.empty: st.info('No companies pass all six criteria. Adjust the filters; do not force a recommendation.')
else: st.dataframe(format_table(buys),hide_index=True,use_container_width=True)
st.download_button('Download current BUY list (CSV)',format_table(buys).to_csv(index=False),'buy_candidates.csv','text/csv')

if not results.empty:
    st.subheader('Profitability versus valuation')
    fig=px.scatter(results,x='BM',y='GPA',color='status',hover_name='ticker',hover_data=['name','FCF_yield','score'],labels={'BM':'Book-to-market (%)','GPA':'Gross profit / assets (%)','status':'Screen result'},color_discrete_map={'BUY candidate':'#16835b','Not selected':'#8793a3'})
    fig.add_vline(x=bm,line_dash='dash'); fig.add_hline(y=gpa,line_dash='dash')
    st.plotly_chart(fig,use_container_width=True)
    st.subheader('Company research and peer comparison')
    ticker=st.selectbox('Inspect a company',results.ticker.tolist(),format_func=lambda t:t+' — '+str(results.loc[results.ticker.eq(t),'name'].iloc[0]))
    r=results.loc[results.ticker.eq(ticker)].iloc[0]
    med=peers[METRICS].median()
    st.markdown(f"**{r['name']} ({ticker}) — {r['status']}** | Fiscal year ended {r['fiscal_year_end']} | Score: {r.score:.1f}/100")
    comp=pd.DataFrame({'Measure':[LABELS[m] for m in METRICS],'Company':[r[m] for m in METRICS],'Peer median':[med[m] for m in METRICS],'Difference':[r[m]-med[m] for m in METRICS],'Unit':['%','%','%','%','pp']})
    st.dataframe(comp.round(2),hide_index=True,use_container_width=True)
    ranks=pd.DataFrame({'Measure':[LABELS[m] for m in RANK_METRICS],'Peer percentile':[r[m+'_rank'] for m in RANK_METRICS]})
    st.plotly_chart(px.bar(ranks,x='Peer percentile',y='Measure',orientation='h',range_x=[0,100]),use_container_width=True)
    st.write(f"Gross profitability of {r.GPA:.2f}% is {'above' if r.GPA>med.GPA else 'below' if r.GPA<med.GPA else 'equal to'} the peer median ({med.GPA:.2f}%). Its book-to-market of {r.BM:.2f}% represents book equity relative to market price; the FCF yield of {r.FCF_yield:.2f}% indicates annual cash remaining after capital spending relative to market value. Operating margin moved from {r.prior_margin:.2f}% to {r.op_margin:.2f}% ({r.margin_change:+.2f} percentage points).")
    st.write('Screen decision: '+('All required gates passed; investigate whether the valuation discount is justified.' if r.status=='BUY candidate' else 'Not selected because the following gates failed: '+r['unmet criteria']+'.'))
    st.write('Key industry risks to investigate: inventory cycles, customer concentration, technological obsolescence, capital intensity, export controls and the differences between fabless designers and manufacturers. Annual cash flow can be temporarily elevated or depressed.')
    with st.expander('Raw statement inputs for a manual calculation'):
        st.dataframe(pd.DataFrame({'Input':NUM,'USD':[r[m] for m in NUM]}),hide_index=True)
    st.subheader('Written investment conclusions')
    if buys.empty: st.write('No BUY case is supported by the current settings.')
    else:
        for _,a in buys.head(3).iterrows():
            strength=max(RANK_METRICS,key=lambda m:a[m+'_rank']); weakness=min(RANK_METRICS,key=lambda m:a[m+'_rank'])
            st.markdown(f"**{a.ticker} — {a['name']} | {a.score:.1f}/100**")
            st.write(f"The company passes all six gates. GPA is {a.GPA:.2f}% (peer median {med.GPA:.2f}%), book-to-market is {a.BM:.2f}% (median {med.BM:.2f}%) and FCF yield is {a.FCF_yield:.2f}% (median {med.FCF_yield:.2f}%). The strongest relative factor is {LABELS[strength].lower()} ({a[strength+'_rank']:.0f}th percentile); the weakest is {LABELS[weakness].lower()} ({a[weakness+'_rank']:.0f}th percentile). The operating margin change of {a.margin_change:+.2f} pp provides additional context. Review the latest filings and company-specific risks before forming a final investment view.")
    with st.expander('All screened peers, including rejected companies'):
        st.dataframe(format_table(results),hide_index=True,use_container_width=True)
        st.download_button('Download ranked peers',format_table(results).to_csv(index=False),'ranked_peers.csv','text/csv')

with st.expander('Methodology and formulas',expanded=True):
    st.markdown('''- **Gross profitability (GPA)** = gross profit ÷ latest annual total assets. Measures productive use of assets (Chapter 2; confirm course convention).
- **Book-to-market (B/M)** = common book equity ÷ snapshot equity market cap (Chapter 2). A high value may signal a discount or genuine business problems.
- **Free cash flow yield** = (operating cash flow − absolute capital expenditure) ÷ snapshot market cap. An equity-value cash flow proxy; not unlevered enterprise FCF.
- **Operating margin** = operating income ÷ revenue. Positive margin is required.
- **Margin change** = latest annual operating margin − prior annual operating margin, in percentage points.
- **Composite score** = weighted average of within-peer percentiles of GPA, B/M, FCF yield and margin change (default weights 30%, 25%, 25%, 20%). Tied values receive average ranks. Operating margin is an independent gate.
- **BUY rule:** all six adjustable gates must pass, with positive B/M, FCF yield and operating margin. No missing inputs are replaced with zeros. Ranks use all complete eligible peers after the size filter, not just companies passing the BUY gates.
- **Scope:** Yahoo Finance's US-region Semiconductors equity screener, excluding your pitch company before collection. Equipment and materials are a separate Yahoo industry. Annual reporting periods must align; USD quote and reporting currencies must match. Financial periods older than 550 days at the collection date are excluded. Data is a snapshot, not a historical backtest or live feed.''')
with st.expander('Data coverage and exclusions'):
    coverage=pd.DataFrame({'Measure':METRICS,'Missing records':[int(d[m].isna().sum()) for m in METRICS]})
    st.dataframe(coverage,hide_index=True)
    st.write(f'{len(d)-int(d.eligible.sum())} records excluded for incomplete, non-USD or stale data. {int(d.eligible.sum())-len(peers)} complete records excluded by the size filter.')
    st.dataframe(d[['ticker','name','fiscal_year_end','financial_currency','quote_currency','data_status','eligible']],hide_index=True,use_container_width=True)

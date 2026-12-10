#!/usr/bin/env python3
"""One-way omnibus ANOVA with BH, followed by labeled exploratory contrasts."""
import io
import math
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from copie_stats.pairwise import melt_long,annotate_axis
from copie_stats.anova import run_anova,followup_contrasts,heatmap_annotations
from copie_stats.umap_analysis import figure_png

st.set_page_config(page_title='NMR ANOVA',layout='wide')
st.title('🔬 NMR Metabolomics – ANOVA Explorer')
st.caption('One-way ANOVA assumes independent observations and equal group variances. BH adjusts the omnibus tests across eligible metabolites. Follow-up Student t-tests are exploratory and unadjusted; omnibus screening does not establish FDR control for these contrasts.')

@st.cache_data(ttl=3600,max_entries=10,show_spinner='Running ANOVA…')
def compute(content):
    long=melt_long(pd.read_csv(io.BytesIO(content)))
    return long,run_anova(long)

upload=st.file_uploader('Upload wide-format CSV',type='csv',key='anova.upload')
if upload is None: st.info('Upload a CSV to begin.');st.stop()
try:
    long,omnibus=compute(upload.getvalue())
except (ValueError,pd.errors.ParserError) as exc:
    st.error(str(exc));st.stop()
st.subheader('Omnibus tests across metabolites')
st.dataframe(omnibus,hide_index=True)
st.download_button('Download all omnibus results',omnibus.to_csv(index=False).encode(),'anova_omnibus.csv','text/csv')
significant=omnibus[omnibus['BH-adjusted omnibus p-value']<.05]
st.download_button('Download significant omnibus results',significant.to_csv(index=False).encode(),'anova_significant.csv','text/csv')
if significant.empty: st.info('No significant omnibus tests at BH-adjusted p < .05.');st.stop()
n_top=st.sidebar.number_input('Top metabolites to display',1,len(significant),min(16,len(significant)))
metabolites=significant.head(n_top).Metabolite.tolist()
groups=list(pd.unique(long.Group))
order=st.sidebar.multiselect('Group order (select every group)',groups,default=groups)
if len(order)!=len(groups) or set(order)!=set(groups):
    st.sidebar.warning('Select each group once. Original order is shown.');order=groups
base=sns.color_palette('tab10',len(groups)).as_hex()
palette={g:st.sidebar.color_picker(str(g),base[i],key=f'anova.color.{g}') for i,g in enumerate(groups)}
fs=st.sidebar.slider('Font size',8,24,12)
show_all=st.sidebar.checkbox('Show nonsignificant exploratory contrasts',False)
contrasts=followup_contrasts(long,metabolites,groups)
st.subheader('Exploratory follow-up contrasts')
st.caption('Family described here: all pairwise group contrasts within each displayed metabolite. Values are raw two-sided equal-variance Student t-test p-values; no multiple-testing adjustment is applied to this table or its stars.')
st.dataframe(contrasts,hide_index=True)
st.download_button('Download exploratory contrasts',contrasts.to_csv(index=False).encode(),'anova_exploratory_raw_contrasts.csv','text/csv')
annotations=contrasts if show_all else contrasts[contrasts['Raw p-value']<.05]

def show(fig,name):
    try:
        st.pyplot(fig)
        st.download_button('Download '+name,figure_png(fig),name,'image/png')
    finally:
        plt.close(fig)

if st.sidebar.checkbox('Display clustered heatmap',False):
    pivot=long.pivot_table(index='Metabolite',columns='Group',values='Level',observed=True).reindex(index=metabolites,columns=order)
    if pivot.isna().any().any():
        st.warning('Clustered heatmap unavailable: one or more displayed group means are missing.')
    else:
        cg=sns.clustermap(pivot,cmap='viridis',annot=False,row_cluster=len(pivot)>1,
                          col_cluster=len(order)>1,figsize=(max(10,len(order)*4),max(6,len(pivot)*.7)))
        for cell in heatmap_annotations(cg.data2d,annotations):
            cg.ax_heatmap.text(cell['x'],cell['y'],cell['text'],ha='center',va='center',fontsize=7,
                               bbox=dict(facecolor='white',alpha=.65,edgecolor='none'))
        st.caption('Cell text: uploaded group mean, followed by explicitly named raw-p contrasts. Rows and columns follow the displayed clustering.')
        show(cg.fig,'anova_clustered_heatmap.png')

def box(ax,met):
    sub=long[long.Metabolite==met]
    sns.boxplot(data=sub,x='Group',y='Level',order=order,hue='Group',hue_order=order,palette=palette,legend=False,ax=ax)
    sns.stripplot(data=sub,x='Group',y='Level',order=order,color='black',size=4,ax=ax)
    annotate_axis(ax,annotations,met,order,value='Raw p-value')
    ax.set_title(str(met),fontsize=fs);ax.set_xlabel('');ax.tick_params(axis='x',labelrotation=30)

columns=st.sidebar.number_input('Boxplot columns',1,len(metabolites),min(4,len(metabolites)))
rows=math.ceil(len(metabolites)/columns)
fig,axes=plt.subplots(rows,columns,figsize=(columns*4.5,rows*4.5),squeeze=False)
for ax,met in zip(axes.flat,metabolites): box(ax,met)
for ax in list(axes.flat)[len(metabolites):]: ax.axis('off')
fig.tight_layout();show(fig,'anova_boxplots.png')
selected=st.selectbox('Single-metabolite view',metabolites)
fig,ax=plt.subplots(figsize=(7,5));box(ax,selected);show(fig,'anova_single_metabolite.png')
st.caption('Plot stars are raw exploratory p-values: * ≤ .05, ** ≤ .01, *** ≤ .001, **** ≤ .0001.')

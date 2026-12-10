"""Omnibus BH and clearly identified, unadjusted exploratory contrasts."""
from itertools import combinations
import warnings
import numpy as np
import pandas as pd
from scipy.stats import f_oneway
from .pairwise import bh_adjust,test_pair


def run_anova(long):
    groups=list(pd.unique(long.Group))
    rows=[]
    for met,sub in long.groupby('Metabolite',observed=True,sort=True):
        arrays=[sub.loc[sub.Group==g,'Level'].to_numpy(dtype=float) for g in groups]
        arrays=[x[np.isfinite(x)] for x in arrays]
        p=np.nan;status='Testable'
        if len(groups)<2 or any(len(x)<2 for x in arrays):
            status='Fewer than two finite observations in a group'
        else:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning)
                p=float(f_oneway(*arrays).pvalue)
            if not np.isfinite(p): p=np.nan;status='Test returned a nonfinite p-value'
        rows.append({'Metabolite':met,'Raw omnibus p-value':p,'Status':status})
    result=pd.DataFrame(rows,columns=['Metabolite','Raw omnibus p-value','Status'])
    result['BH-adjusted omnibus p-value']=bh_adjust(result['Raw omnibus p-value'])
    return result.sort_values('BH-adjusted omnibus p-value',kind='stable')


def followup_contrasts(long,metabolites,groups):
    rows=[]
    for met in metabolites:
        sub=long[long.Metabolite==met]
        for g1,g2 in combinations(groups,2):
            p,n1,n2,status=test_pair(sub.loc[sub.Group==g1,'Level'],sub.loc[sub.Group==g2,'Level'],'student')
            rows.append({'Metabolite':met,'Group 1':g1,'Group 2':g2,'Raw p-value':p,
                         'n1':n1,'n2':n2,'Status':status,
                         'Family':'Unadjusted exploratory contrasts within metabolite'})
    return pd.DataFrame(rows,columns=['Metabolite','Group 1','Group 2','Raw p-value','n1','n2','Status','Family'])


def heatmap_annotations(displayed,contrasts):
    """Use the *displayed* clustered rows and columns, with explicit contrast names."""
    annotations=[]
    for row,met in enumerate(displayed.index):
        for col,group in enumerate(displayed.columns):
            selected=contrasts[(contrasts.Metabolite==met)&(contrasts['Group 1']==group)]
            text=[f'{displayed.loc[met,group]:.2f}']
            for record in selected.to_dict('records'):
                p=record['Raw p-value']
                value=f'{p:.2g}' if np.isfinite(p) else 'untestable'
                text.append(f"{record['Group 1']} vs {record['Group 2']}: raw p={value}")
            annotations.append({'metabolite':met,'group':group,'x':col+.5,'y':row+.5,'text':'\n'.join(text)})
    return annotations

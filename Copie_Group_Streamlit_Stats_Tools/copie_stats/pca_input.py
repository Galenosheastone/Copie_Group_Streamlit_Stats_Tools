"""Strict CSV parsing and explicit, reproducible PCA exclusion audit."""
import csv
import io
import numpy as np
import pandas as pd


def clean_pca_csv(content):
    try:
        text=content.decode('utf-8-sig')
    except UnicodeDecodeError as exc:
        line=content[:exc.start].count(b'\n')+1
        raise ValueError(f'Invalid UTF-8 near line {line}; no PCA was fitted.') from exc
    reader=csv.reader(io.StringIO(text,newline=''),strict=True)
    records=[]; locations=[]
    try:
        for record in reader:
            if record:
                records.append(record);locations.append(reader.line_num)
    except csv.Error as exc:
        raise ValueError(f'Malformed CSV near line {reader.line_num}: {exc}. No PCA was fitted.') from exc
    if not records or len(records[0])<3:
        raise ValueError('CSV requires sample ID, group, and at least one feature column.')
    header=records[0]
    if len(set(header))!=len(header) or any(not c.strip() for c in header):
        raise ValueError('CSV column names must be nonempty and unique.')
    audit=[]
    def record(entity,identifier,reason,details=''):
        audit.append({'Entity':entity,'ID or feature':str(identifier),'Reason':reason,'Details':details})
    valid_rows=[]; valid_lines=[]
    for row,line in zip(records[1:],locations[1:]):
        if len(row)!=len(header):
            record('CSV record',row[0] if row else f'line {line}', 'Malformed field count',
                   f'Line {line}: expected {len(header)} fields, found {len(row)}; excluded')
        else:
            valid_rows.append(row); valid_lines.append(line)
    frame=pd.DataFrame(valid_rows,columns=header)
    sample,group=header[:2]; features=header[2:]
    missing_tokens={'','na','nan','null','none'}
    invalid_meta=frame[[sample,group]].apply(lambda col: col.str.strip().str.lower().isin(missing_tokens))
    excluded=invalid_meta.any(axis=1)
    for index in frame.index[excluded]:
        identifier=frame.loc[index,sample] or f'CSV line {valid_lines[index]}'
        record('Sample',identifier,'Missing sample identifier or class',', '.join(invalid_meta.columns[invalid_meta.loc[index]]))
    frame=frame.loc[~excluded].copy()
    for feature in features:
        frame[feature]=pd.to_numeric(frame[feature],errors='coerce').replace([np.inf,-np.inf],np.nan)
    for feature in features:
        if frame[feature].isna().all():
            record('Feature',feature,'All values missing, nonnumeric, or nonfinite')
            frame.drop(columns=feature,inplace=True)
        elif frame[feature].nunique(dropna=True)<=1:
            record('Feature',feature,'Constant feature before sample exclusions')
            frame.drop(columns=feature,inplace=True)
    remaining=list(frame.columns[2:])
    missing=frame[remaining].isna()
    for index in frame.index[missing.any(axis=1)]:
        record('Sample',frame.loc[index,sample],'Missing, nonnumeric, or nonfinite feature value',', '.join(missing.columns[missing.loc[index]]))
    frame=frame.loc[~missing.any(axis=1)].copy()
    for feature in remaining:
        if frame[feature].nunique(dropna=True)<=1:
            record('Feature',feature,'Constant feature after sample exclusions')
            frame.drop(columns=feature,inplace=True)
    frame=frame.sort_values(sample,kind='stable').reset_index(drop=True)
    return frame,pd.DataFrame(audit,columns=['Entity','ID or feature','Reason','Details'])

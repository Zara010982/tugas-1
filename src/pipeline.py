"""Reproducible PRDECT-ID data quality, EDA and grouped regression.
Run from project root: python src/pipeline.py [--csv data/raw/PRDECT-ID Dataset.csv]
Source is CC BY 4.0, cite doi:10.17632/574v66hf2v.1.
No synthetic or fabricated observations are inserted.
"""
from __future__ import annotations
import argparse, hashlib, json, re, sys
from pathlib import Path
from datetime import datetime, timezone
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance

ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'data'/'raw'
PROC=ROOT/'data'/'processed'
TABS=ROOT/'tables'
FIGS=ROOT/'figures'
RES=ROOT/'results'
LOG=ROOT/'logs'
SOURCE='https://data.mendeley.com/datasets/574v66hf2v/1'
URLS=[
'https://data.mendeley.com/public-files/datasets/574v66hf2v/files/f258d159-c678-42f1-9634-edf091a0b1f3/file_downloaded',
'https://huggingface.co/datasets/ZakyF/PRDECT-ID/resolve/main/PRDECT-ID%20Dataset.csv',
]
REQUIRED=['Category','Product Name','Location','Price','Overall Rating','Number Sold','Total Review','Customer Rating','Customer Review','Sentiment','Emotion']
NUM=['Price','Overall Rating','Number Sold','Total Review','Customer Rating']
KEY=['Category','Product Name','Location','Price','Overall Rating','Number Sold','Total Review']

def ensure_dirs():
 for d in [RAW,PROC,TABS,FIGS,RES,LOG]: d.mkdir(parents=True,exist_ok=True)

def read_csv_safely(path):
 for enc in ['utf-8-sig','cp1252','latin-1']:
  try: return pd.read_csv(path,encoding=enc,low_memory=False),enc
  except UnicodeDecodeError: continue
 raise RuntimeError('CSV encoding tidak dapat dibaca.')

def try_download(dst):
 import requests
 errs=[]
 for url in URLS:
  try:
   r=requests.get(url,timeout=35,headers={'User-Agent':'Academic-Data-Analysis/1.0'})
   r.raise_for_status()
   if not r.content.startswith(b'Category,') or len(r.content)<500_000: raise ValueError('Respons bukan CSV PRDECT-ID yang valid')
   dst.write_bytes(r.content)
   return dst
  except Exception as ex: errs.append(f'{url}: {type(ex).__name__} {str(ex)[:110]}')
 print('Unduhan tidak berhasil. Download manual CSV dari',SOURCE,'ke',dst, file=sys.stderr)
 for e in errs: print(' -',e,file=sys.stderr)
 raise SystemExit(2)

def money_fmt(x): return 'Rp'+format(x,',.0f').replace(',','.')
def to_num(ser):
 if pd.api.types.is_numeric_dtype(ser): return pd.to_numeric(ser,errors='coerce')
 txt=ser.astype('string').str.strip().str.replace(r'(?i)rp\s*','',regex=True)
 txt=txt.str.replace(r'\s+','',regex=True)
 # Plain original data is numeric; if commas and dots mixed: comma thousands, dot decimal
 txt=txt.str.replace(',','',regex=False)
 return pd.to_numeric(txt,errors='coerce')

def to_key_value(series): return series.astype('string').fillna('').str.strip().str.casefold().str.replace(r'\s+',' ',regex=True)

def metrics(y, p):
 p=np.maximum(0, np.asarray(p, dtype=float))
 y=np.asarray(y, dtype=float)
 return {'MAE':float(mean_absolute_error(y,p)), 'RMSE':float(np.sqrt(mean_squared_error(y,p))), 'R2':float(r2_score(y,p)), 'MedAE':float(np.median(np.abs(y-p)))}

def save_plot(fig,name):
 fig.tight_layout(); fig.savefig(FIGS/name,dpi=200,bbox_inches='tight'); plt.close(fig)

def charts(prod):
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
 fig,ax=plt.subplots(figsize=(8,4)); x=prod.loc[prod['Price']>0,'Price']; ax.hist(np.log10(x),bins=35,color='#157A8C',edgecolor='white');ax.set_xlabel('log10 harga (Rp)');ax.set_ylabel('Jumlah produk');ax.set_title('Distribusi harga (skala log10)');save_plot(fig,'01_distribusi_harga.png')
 fig,ax=plt.subplots(figsize=(8,4)); ax.hist(prod['Overall Rating'].dropna(),bins=18,color='#157A8C',edgecolor='white');ax.set_xlabel('Rating produk');ax.set_ylabel('Jumlah produk');ax.set_title('Distribusi overall rating');save_plot(fig,'02_distribusi_rating.png')
 fig,ax=plt.subplots(figsize=(8,5));ax.scatter(prod['Price'],prod['Number Sold'],s=13,alpha=.24,c='#146A78');ax.set_xscale('log');ax.set_yscale('log');ax.set_xlabel('Harga (Rp; log)');ax.set_ylabel('Jumlah terjual (log)');ax.set_title('Harga dan jumlah terjual: hubungan deskriptif');save_plot(fig,'03_harga_vs_terjual.png')
 cat=prod.groupby('Category').agg(n=('Category','size'),median_sold=('Number Sold','median'),sum_snapshot_sold=('Number Sold','sum')).sort_values('median_sold',ascending=False).head(12)
 fig,ax=plt.subplots(figsize=(9,6));ax.barh(cat.index[::-1],cat['median_sold'][::-1],color='#16798A');ax.set_xlabel('Median Number Sold (per produk)');ax.set_title('12 kategori dengan median penjualan tertinggi');save_plot(fig,'04_penjualan_kategori.png')
 fig,ax=plt.subplots(figsize=(8,4)); data=[np.log1p(prod[c].clip(lower=0).to_numpy()) for c in ['Price','Number Sold']]
 ax.boxplot(data,tick_labels=['log1p(harga)','log1p(jumlah terjual)'],patch_artist=True,boxprops={'facecolor':'#B5E2DE'});ax.set_title('Penyebaran variabel (skala log)');save_plot(fig,'05_boxplot.png')
 fig,ax=plt.subplots(figsize=(6,5));corr=prod[['Price','Overall Rating','Number Sold','Total Review']].corr(method='spearman');im=ax.imshow(corr.to_numpy(),cmap='BrBG',vmin=-1,vmax=1);ax.set_xticks(range(4),corr.columns,rotation=40,ha='right');ax.set_yticks(range(4),corr.index)
 for (i,j),v in np.ndenumerate(corr.to_numpy()): ax.text(j,i,f'{v:.2f}',ha='center',va='center',fontsize=10)
 fig.colorbar(im,ax=ax,shrink=.8);ax.set_title('Korelasi Spearman (bukan sebab-akibat)');save_plot(fig,'06_korelasi_spearman.png')


def model_fit(prod):
 features=['Price','Overall Rating','Category'];target='Number Sold'
 prod=prod[prod[target].notna() & prod['Category'].notna() & prod['Overall Rating'].notna() & prod['Price'].notna()].copy()
 if len(prod)<40: raise ValueError('Jumlah produk valid kurang dari 40; tidak cukup untuk model.')
 prod['_group']=to_key_value(prod['Category'])+'|'+to_key_value(prod['Product Name'])+'|'+to_key_value(prod['Location'])
 X=prod[features];y=prod[target];g=prod['_group']
 split=GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42)
 dev_i,test_i=next(split.split(X,y,g))
 dev=prod.iloc[dev_i].copy();test=prod.iloc[test_i].copy()
 split2=GroupShuffleSplit(n_splits=1,test_size=.25,random_state=42)
 tr_i,val_i=next(split2.split(dev[features],dev[target],dev['_group']))
 train=dev.iloc[tr_i];val=dev.iloc[val_i]
 if set(dev['_group']).intersection(set(test['_group'])):raise AssertionError('Group leakage into test')
 def pipeline(alpha):
  num=Pipeline([('log',FunctionTransformer(np.log1p,feature_names_out='one-to-one')),('impute',SimpleImputer(strategy='median'))])
  cat=Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore'))])
  prep=ColumnTransformer([('number',num,['Price']),('rating',SimpleImputer(strategy='median'),['Overall Rating']),('category',cat,['Category'])])
  return TransformedTargetRegressor(regressor=Pipeline([('preprocess',prep),('model',Ridge(alpha=alpha))]),func=np.log1p,inverse_func=np.expm1,check_inverse=False)
 tuning=[]
 for alpha in [0.1,1,10,100]:
  m=pipeline(alpha).fit(train[features],train[target]); mval=metrics(val[target],m.predict(val[features]));tuning.append({'alpha':alpha,'validation_MAE':mval['MAE'],'validation_RMSE':mval['RMSE']})
 pd.DataFrame(tuning).to_csv(TABS/'06_tuning_validation.csv',index=False)
 alpha=min(tuning,key=lambda a:a['validation_MAE'])['alpha']
 ridge=pipeline(alpha).fit(dev[features],dev[target])
 dummy=DummyRegressor(strategy='median').fit(dev[features],dev[target]); predictions=[]
 for name,model in [('Dummy_median',dummy),('Ridge_log_target',ridge)]:
  pp=np.maximum(0,model.predict(test[features]));me=metrics(test[target],pp);predictions.append({'model':name,'n_test':len(test),**me})
 mt=pd.DataFrame(predictions);mt.to_csv(TABS/'07_test_model_metrics.csv',index=False)
 pred=test[['Category','Product Name','Location','Price','Overall Rating','Number Sold']].copy(); pred['pred_baseline']=np.maximum(0,dummy.predict(test[features]));pred['pred_ridge']=np.maximum(0,ridge.predict(test[features]));pred['abs_error_ridge']=(pred['pred_ridge']-pred['Number Sold']).abs();pred.to_csv(TABS/'08_test_predictions.csv',index=False)
 subgroup=pred.groupby('Category').agg(n=('Category','size'),MAE=('abs_error_ridge','mean')).reset_index().sort_values('MAE',ascending=False);subgroup.to_csv(TABS/'09_subgroup_error.csv',index=False)
 imp=permutation_importance(ridge,test[features],test[target],scoring='neg_mean_absolute_error',n_repeats=8,random_state=42)
 impdf=pd.DataFrame({'feature':features,'permutation_MAE_increase':imp.importances_mean,'std':imp.importances_std}).sort_values('permutation_MAE_increase',ascending=False)
 impdf.to_csv(TABS/'10_permutation_importance.csv',index=False)
 fig,ax=plt.subplots(figsize=(7,4));ax.barh(impdf['feature'][::-1],impdf['permutation_MAE_increase'][::-1],color='#1B8292');ax.set_xlabel('Penambahan MAE setelah permutasi');ax.set_title('Pentingnya fitur secara prediktif (bukan kausal)');save_plot(fig,'07_permutation_importance.png')
 fig,ax=plt.subplots(figsize=(8,5));ax.scatter(np.log1p(test[target]),np.log1p(pred['pred_ridge']),s=18,alpha=.4,color='#16778A');bound=max(np.log1p(test[target]).max(),np.log1p(pred['pred_ridge']).max());ax.plot([0,bound],[0,bound],ls='--',c='#D68C3F');ax.set_xlabel('log1p (aktual)');ax.set_ylabel('log1p (prediksi)');ax.set_title('Aktual vs prediksi: test set');save_plot(fig,'08_aktual_vs_prediksi.png')
 # bootstrap uncertainty from held-out test, 300 resamples
 rng=np.random.default_rng(42); yarr=test[target].to_numpy();parr=pred['pred_ridge'].to_numpy();boots=[]
 for i in range(300):
  ind=rng.integers(0,len(yarr),len(yarr));boots.append(mean_absolute_error(yarr[ind],parr[ind]))
 lo,hi=np.percentile(boots,[2.5,97.5])
 return {'n_train':len(train),'n_val':len(val),'n_test':len(test),'n_product_model':len(prod),'best_alpha':alpha,'metrics':predictions,'bootstrap_MAE_95CI':[float(lo),float(hi)],'n_groups_total':int(g.nunique()),'no_group_leakage':True}

def main():
 parser=argparse.ArgumentParser(description='PRDECT-ID reproducible project (Tugas 2-4)');parser.add_argument('--csv',type=Path,default=RAW/'PRDECT-ID Dataset.csv');args=parser.parse_args()
 ensure_dirs();csv=args.csv
 if not csv.exists(): try_download(csv)
 file_bytes=csv.read_bytes();sha=hashlib.sha256(file_bytes).hexdigest()
 raw,enc=read_csv_safely(csv)
 raw.columns=[str(c).strip().lstrip('\ufeff') for c in raw.columns]
 # canonical common variant from other releases
 if 'Total Reviews' in raw and 'Total Review' not in raw: raw=raw.rename(columns={'Total Reviews':'Total Review'})
 missing=set(REQUIRED)-set(raw.columns)
 if missing:raise ValueError(f'Kolom penting tidak ada: {missing}. Kolom ditemukan: {raw.columns.tolist()}')
 raw_count=len(raw);exact_duplicates=int(raw.duplicated().sum());na=raw.isna().sum()
 pd.DataFrame({'column':raw.columns,'dtype_before':[str(raw[c].dtype) for c in raw.columns],'n_missing':[int(na[c]) for c in raw.columns],'n_unique':[int(raw[c].nunique()) for c in raw.columns]}).to_csv(TABS/'01_data_profile.csv',index=False)
 clean=raw.copy()
 for c in NUM:clean[c]=to_num(clean[c])
 for c in ['Category','Product Name','Location','Sentiment','Emotion']:clean[c]=clean[c].astype('string').str.strip()
 invalid=(clean['Price'].isna() | (clean['Price']<=0) | clean['Number Sold'].isna() | (clean['Number Sold']<0) | clean['Overall Rating'].isna() | ~clean['Overall Rating'].between(0,5) |clean['Category'].isna()|clean['Product Name'].isna())
 invalid_count=int(invalid.sum());clean=clean[~invalid].copy()
 # Do not remove valid high values as 'outliers'; flag them for inspection.
 p=clean[['Price','Number Sold']]
 oq=[]
 for c in p:
  q1,q3=p[c].quantile([.25,.75]);iqr=q3-q1;oq.append({'variable':c,'Q1':q1,'Q3':q3,'IQR':iqr,'lower_fence':max(0,q1-1.5*iqr),'upper_fence':q3+1.5*iqr,'n_flagged':int(((p[c]<q1-1.5*iqr)|(p[c]>q3+1.5*iqr)).sum())})
 pd.DataFrame(oq).to_csv(TABS/'02_outliers_IQR.csv',index=False)
 # Data is review level; to answer product-level questions, collapse repeated product snapshots.
 snapshot_key=clean[KEY].astype('string').fillna('<NA>')
 clean['_snapshot_key']=snapshot_key.agg('|'.join,axis=1)
 product=clean.drop_duplicates('_snapshot_key').copy().drop(columns=['_snapshot_key'])
 reviewed=clean.drop_duplicates().copy()
 product.to_csv(PROC/'product_snapshots.csv',index=False)
 reviewed.to_csv(PROC/'reviews_cleaned.csv',index=False)
 cat=product.groupby('Category').agg(n_produk=('Category','size'),median_harga=('Price','median'),median_terjual=('Number Sold','median'),mean_rating=('Overall Rating','mean')).reset_index().sort_values('median_terjual',ascending=False)
 cat.to_csv(TABS/'03_ringkasan_kategori.csv',index=False)
 summary=product[['Price','Overall Rating','Number Sold','Total Review']].describe(percentiles=[.25,.5,.75,.95]).T.reset_index().rename(columns={'index':'variable'})
 summary.to_csv(TABS/'04_statistik_deskriptif.csv',index=False)
 corr=product[['Price','Overall Rating','Number Sold','Total Review']].corr(method='spearman');corr.to_csv(TABS/'05_korelasi_spearman.csv')
 charts(product)
 mod=model_fit(product)
 report={'source':SOURCE,'source_version':'1','source_license':'CC BY 4.0','access_timestamp_utc':datetime.now(timezone.utc).isoformat(),'file_name':csv.name,'sha256':sha,'file_size_bytes':len(file_bytes),'encoding':enc,'review_rows_original':raw_count,'full_row_duplicates':exact_duplicates,'invalid_rows_excluded':invalid_count,'valid_review_rows':len(clean),'unique_product_snapshots':len(product),'n_categories_observed':int(product['Category'].nunique()),'missing_by_column':{k:int(v) for k,v in na.items()},'NOTE':'Unit produk merupakan proksi snapshot berdasar 7 kolom, bukan identitas penjual atau ID produk permanen. Tidak ada kolom diskon.',**mod}
 (RES/'hasil_analisis.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
 (LOG/'cleaning_log.txt').write_text('\n'.join([f'Input: {csv}',f'SHA256: {sha}',f'Jumlah ulasan sumber: {raw_count}',f'Duplikasi persis: {exact_duplicates}',f'Baris invalid dikecualikan: {invalid_count}',f'Jumlah snapshot produk: {len(product)}',f'Output diproduksi: {datetime.now(timezone.utc).isoformat()}','Kunci snapshot terdiri dari: '+', '.join(KEY),'Outlier numerik tidak dihapus otomatis.','Kolom diskon tidak ada di PRDECT-ID.']),encoding='utf-8')
 print(json.dumps(report,indent=2,ensure_ascii=False))

if __name__=='__main__': main()

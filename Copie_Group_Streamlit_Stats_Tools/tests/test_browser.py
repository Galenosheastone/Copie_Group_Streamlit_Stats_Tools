"""Opt-in real-browser downloads and independent sessions on read-only app code.

Run with COPIE_BROWSER_TESTS=1 and a Playwright Chromium installation (or set
COPIE_BROWSER_EXECUTABLE to an existing compatible Chrome/Chromium executable).
"""
import importlib.util
import io
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from tests.test_pairwise import pd

READY=os.environ.get('COPIE_BROWSER_TESTS')=='1' and all(importlib.util.find_spec(n) for n in ('playwright','streamlit','umap','xgboost','sklearn','seaborn','shap','adjustText'))
ROOT=Path(__file__).resolve().parents[1]/'Copie_Group_Streamlit_Stats_Tools'

@unittest.skipUnless(READY,'Real browser/dependency suite not enabled or unavailable')
class BrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from playwright.sync_api import sync_playwright
        cls.temp=tempfile.TemporaryDirectory(prefix='copie-browser-')
        cls.addClassCleanup(cls.temp.cleanup)
        temp=Path(cls.temp.name)
        cls.app=temp/'app'
        shutil.copytree(ROOT,cls.app,ignore=shutil.ignore_patterns('__pycache__','.venv'))
        entries=list(cls.app.rglob('*'))+[cls.app]
        for path in entries: path.chmod(0o555 if path.is_dir() else 0o444)
        def writable():
            for path in entries:
                if path.exists(): path.chmod(0o755 if path.is_dir() else 0o644)
        cls.addClassCleanup(writable)
        try:
            probe=cls.app/'write-probe'
            probe.write_text('must fail')
        except PermissionError:
            pass
        else:
            probe.unlink()
            raise unittest.SkipTest('Read-only application permissions are not enforced for this process identity.')
        with socket.socket() as sock:
            try: sock.bind(('127.0.0.1',0))
            except OSError as exc: raise unittest.SkipTest(f'Loopback binding unavailable: {exc}')
            port=sock.getsockname()[1]
        cls.base=f'http://127.0.0.1:{port}'
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR=str(temp/'mpl'),
                 NUMBA_CACHE_DIR=str(temp/'numba'),XDG_CACHE_HOME=str(temp/'cache'),
                 STREAMLIT_BROWSER_GATHER_USAGE_STATS='false')
        log=(temp/'server.log').open('w')
        cls.addClassCleanup(log.close)
        cls.server=subprocess.Popen([sys.executable,'-m','streamlit','run','app.py',
            '--server.headless=true','--server.address=127.0.0.1',f'--server.port={port}'],cwd=cls.app,env=env,stdout=log,stderr=subprocess.STDOUT)
        def stop_server():
            cls.server.terminate()
            try: cls.server.wait(timeout=10)
            except subprocess.TimeoutExpired: cls.server.kill();cls.server.wait()
        cls.addClassCleanup(stop_server)
        for _ in range(300):
            try:
                with urllib.request.urlopen(cls.base+'/_stcore/health',timeout=1) as response:
                    if response.status==200: break
            except Exception:
                if cls.server.poll() is not None: raise RuntimeError((temp/'server.log').read_text())
                time.sleep(.1)
        else: raise RuntimeError('Streamlit did not become healthy: '+(temp/'server.log').read_text())
        cls.playwright=sync_playwright().start();cls.addClassCleanup(cls.playwright.stop)
        executable=os.environ.get('COPIE_BROWSER_EXECUTABLE')
        try:
            cls.browser=cls.playwright.chromium.launch(headless=True,**({'executable_path':executable} if executable else {}))
        except Exception as exc:
            raise unittest.SkipTest(f'Chromium unavailable: {exc}')
        cls.addClassCleanup(cls.browser.close)

    def open_page(self,context,needle):
        page=context.new_page();page.set_default_timeout(90000)
        page.goto(self.base)
        links=page.locator('[data-testid="stSidebarNav"] a')
        links.first.wait_for()
        url=None
        for link in links.all():
            href=link.get_attribute('href') or ''
            if needle.lower() in href.lower(): url=href;break
        self.assertIsNotNone(url,f'Missing sidebar page {needle}')
        page.goto(url if url.startswith('http') else self.base+('/' if not url.startswith('/') else '')+url)
        page.locator('input[type=file]').wait_for(state='attached')
        return page

    def download(self,page,name):
        with page.expect_download() as pending:
            page.get_by_role('button',name=name,exact=True).click()
        download=pending.value
        self.assertIsNone(download.failure())
        return Path(download.path()).read_bytes()

    def test_two_sessions_same_filename_distinct_contents_and_exports(self):
        contexts=[self.browser.new_context(accept_downloads=True) for _ in range(2)]
        self.addCleanup(lambda:[context.close() for context in contexts])
        raw=pd.read_csv(ROOT/'example_data/EXAMPLE_DATA_GOOD_2group.csv')
        other=raw.copy();other.iloc[:,0]=['session-two-'+str(v) for v in other.iloc[:,0]]
        other.iloc[0,2:]=other.iloc[0,2:]*5
        pages=[]
        for context,frame in zip(contexts,[raw,other]):
            page=self.open_page(context,'UMAP')
            page.locator('input[type=file]').set_input_files({'name':'same.csv','mimeType':'text/csv','buffer':frame.to_csv(index=False).encode()})
            # Streamlit's visible checkbox label overlays its native input.
            page.get_by_label('Compute SHAP analysis',exact=True).press('Space')
            self.assertFalse(page.get_by_label('Compute SHAP analysis',exact=True).is_checked())
            page.get_by_role('button',name='Run analysis',exact=True).click()
            pages.append(page)
        coordinates=[]
        for page,expected in zip(pages,[raw,other]):
            page.get_by_role('heading',name='Downloads',exact=True).wait_for()
            exported=pd.read_csv(io.BytesIO(self.download(page,'Download umap_2d.csv')))
            self.assertEqual(list(exported.SampleID),list(expected.iloc[:,0]))
            coordinates.append(exported[['UMAP1','UMAP2']].to_numpy())
            self.assertIn(b'Plotly',self.download(page,'Download umap_3d_interactive.html'))
            self.assertTrue(self.download(page,'Download umap_2d.png').startswith(b'\x89PNG'))
            self.assertEqual(page.locator('[data-testid="stException"]').count(),0)
        import numpy as np
        self.assertFalse(np.array_equal(*coordinates))
        self.assertFalse((self.app/'plots').exists())
        self.assertFalse((self.app/'csv').exists())

    def test_affected_pages_with_both_bundled_files(self):
        for filename in ['EXAMPLE_DATA_GOOD_2group.csv','EXAMPLE_DATA_GOOD_USE.csv']:
            for needle in ['NMR_Processing','Pairwise','Streamlit_PCA','PLSDA_streamlit','RF-gPLSDA','ANOVA','UMAP']:
                with self.subTest(file=filename,page=needle):
                    context=self.browser.new_context(accept_downloads=True)
                    try:
                        page=self.open_page(context,needle)
                        page.locator('input[type=file]').set_input_files(str(ROOT/'example_data'/filename))
                        if needle=='NMR_Processing':
                            page.get_by_role('button',name='Process Data',exact=True).click()
                            self.assertIn(b'SampleID',self.download(page,'Download Processed CSV'))
                        elif needle=='Pairwise':
                            if 'USE' in filename:
                                multiselect=page.get_by_label('Pair for global BH across metabolites',exact=True)
                                for group in ['Group_A','Group_B']:
                                    multiselect.click();page.get_by_role('option',name=group,exact=True).click()
                                page.keyboard.press('Escape')
                            page.get_by_role('button',name='Run analysis',exact=True).click()
                            self.assertIn(b'BH-adjusted p-value',self.download(page,'Download global results CSV'))
                        elif needle in ('PLSDA_streamlit','RF-gPLSDA'):
                            page.get_by_label('Permutation iterations',exact=True).fill('2')
                            if needle=='PLSDA_streamlit': page.get_by_label('Maximum components to tune',exact=True).fill('1')
                            page.get_by_role('button',name='Run PLS-DA' if needle=='PLSDA_streamlit' else 'Run RF-gPLSDA',exact=True).click()
                            self.assertTrue(self.download(page,'Download results ZIP').startswith(b'PK'))
                        elif needle=='Streamlit_PCA':
                            self.assertIn(b'PC1',self.download(page,'Download PCA scores CSV'))
                        elif needle=='ANOVA':
                            self.assertIn(b'BH-adjusted omnibus',self.download(page,'Download all omnibus results'))
                        else:
                            page.get_by_role('button',name='Run analysis',exact=True).click()
                            payload=self.download(page,'Download UMAP results ZIP')
                            self.assertTrue(payload.startswith(b'PK'))
                            import zipfile
                            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                                self.assertIn('classifier_shap.csv',archive.namelist())
                                self.assertIn('umap_3d_interactive.html',archive.namelist())
                        self.assertEqual(page.locator('[data-testid="stException"]').count(),0)
                    finally:
                        context.close()

"""Thonny 中打开本文件，点击 Run。"""
import csv
import json
import time
import uuid
from datetime import datetime
from pathlib import Path
from tkinter import Tk, Canvas, StringVar, filedialog as fd, messagebox as mb, simpledialog as sd, ttk
import numpy as np
from algorithms import NAMES, fit_algorithm, infer_algorithm
from model import fit, infer
from portable_model import parameters, predict
from predict_gas import load_curve

HOME=Path.home()/'odor_lab_records'
HOME.mkdir(exist_ok=True)
COLORS=['#087e89','#d06438','#64559c','#37904a']

def synthetic(label,ppm,t,rng):
    amp=np.array([1.,.25]) if label=='H2' else np.array([.25,1.])
    return 1200 - amp*ppm*2*(1-np.exp(-t/9)) + rng.normal(0,2,2)

def entry(parent,text,value,width=10):
    ttk.Label(parent,text=text).pack(side='left')
    v=StringVar(value=value)
    ttk.Entry(parent,textvariable=v,width=width).pack(side='left')
    return v

def button(parent,text,cmd):
    ttk.Button(parent,text=text,command=cmd).pack(side='left',padx=2)

def bar(parent):
    f=ttk.Frame(parent,padding=3); f.pack(fill='x'); return f

class Lab:
    def __init__(self,root):
        self.root=root; root.title('气体采集与识别实验台')
        self.tabs=ttk.Notebook(root); self.tabs.pack(fill='both',expand=True)
        self.acquire=ttk.Frame(self.tabs); self.library=ttk.Frame(self.tabs)
        self.tabs.add(self.acquire,text='动作序列与采集'); self.tabs.add(self.library,text='样本库、训练与识别')
        f=bar(self.acquire)
        self.mode=StringVar(value='模拟')
        ttk.Combobox(f,textvariable=self.mode,values=('模拟','实测串口'),width=9,state='readonly').pack(side='left')
        self.port=entry(f,'串口','',12); self.baud=entry(f,'波特率','115200',7)
        self.channels=entry(f,'通道','2',3); self.batch=entry(f,'实验批次','batch01',11)
        f=bar(self.acquire)
        self.action=StringVar(value='暴露')
        ttk.Combobox(f,textvariable=self.action,values=('空气','暴露','恢复'),width=5,state='readonly').pack(side='left')
        self.sec=entry(f,'持续(s)','60',4); self.gas=entry(f,'气体','H2',7)
        self.ppm=entry(f,'ppm','50',5); self.repeat=entry(f,'循环数','1',3)
        button(f,'追加',self.add); button(f,'删除选中',self.delete)
        self.steps=[('空气',5,'',None),('暴露',60,'H2',50.),('恢复',5,'',None)]
        self.tree=self.table(self.acquire,['开始(s)','动作','持续(s)','气体','参考 ppm'],4)
        self.tree.bind('<Double-1>',self.edit)
        self.refresh()
        f=bar(self.acquire)
        for title,cmd in [('保存序列',self.save_plan),('载入序列',self.open_plan),('执行序列',self.start),('确认已切换',self.confirm),('停止',self.stop)]:
            button(f,title,cmd)
        self.state=StringVar(value='模拟模式可直接执行；暴露窗口为 60 秒')
        ttk.Label(self.acquire,textvariable=self.state,wraplength=740).pack()
        self.canvas=Canvas(self.acquire,width=720,height=220,bg='white');self.canvas.pack(fill='both',expand=True)
        f=bar(self.library)
        for title,cmd in [('载入演示样本',self.demo),('导入已知样本',self.import_sample),('训练并评估',self.train),('选择模型',self.select),('识别新曲线',self.recognize)]:
            button(f,title,cmd)
        options=bar(self.library)
        ttk.Label(options,text='训练算法').pack(side='left')
        self.algorithm=StringVar(value='CNN')
        ttk.Combobox(options,values=('CNN',)+NAMES,state='readonly',
                     textvariable=self.algorithm,width=14).pack(side='left')
        self.samples=self.table(self.library,['来源','批次','类别','ppm','通道数','文件'],8)
        self.samples.bind('<<TreeviewSelect>>',self.preview)
        self.preview_canvas=Canvas(self.library,width=720,height=150,bg='white');self.preview_canvas.pack(fill='both',expand=True)
        self.msg=StringVar(value='先载入演示样本，或导入已知气体与浓度的实测曲线')
        ttk.Label(self.library,textvariable=self.msg,wraplength=720).pack()
        self.matrix=ttk.Frame(self.library);self.matrix.pack()
        self.rows=[];self.model=None;self.legacy=False;self.run=None;self.ser=None;self.pending=None
        self.scan()
        root.protocol('WM_DELETE_WINDOW',self.close)
    def table(self,frame,cols,height):
        t=ttk.Treeview(frame,columns=cols,show='headings',height=height)
        for c in cols:t.heading(c,text=c);t.column(c,width=110,stretch=True)
        t.pack(fill='x');return t
    def check_idle(self):
        if self.run is not None:raise ValueError('请先停止当前序列')
    def refresh(self):
        self.tree.delete(*self.tree.get_children()); start=0
        for i,(a,s,g,p) in enumerate(self.steps):
            self.tree.insert('', 'end',iid=str(i),values=(start,a,s,g,'' if p is None else p));start+=s
    def validate_step(self,a,s,g,p):
        if a not in ('空气','暴露','恢复') or not isinstance(s,int) or s<1:raise ValueError('动作或持续时间无效')
        if a=='暴露' and (s!=60 or not g.strip() or (p is not None and (not np.isfinite(p) or p<0))):
            raise ValueError('暴露必须为 60 秒；未知样品填写“未知”，浓度留空')
        return a,s,g,p
    def add(self):
        self.check_idle();a=self.action.get()
        self.steps.append(self.validate_step(a,int(self.sec.get()),self.gas.get() if a=='暴露' else '',float(self.ppm.get()) if a=='暴露' and self.ppm.get().strip() else None));self.refresh()
    def delete(self):
        self.check_idle()
        for i in sorted(map(int,self.tree.selection()),reverse=True):self.steps.pop(i)
        self.refresh()
    def edit(self,event):
        self.check_idle()
        selected=self.tree.selection()
        if not selected:return
        i=int(selected[0]);a,s,g,p=self.steps[i]
        value=sd.askinteger('编辑动作',f'{a} 持续秒数（暴露固定 60）',initialvalue=s,minvalue=1)
        if value is None:return
        if a=='暴露':
            g=sd.askstring('标签','气体名或未知',initialvalue=g)
            if not g:return
            text=sd.askstring('浓度','参考 ppm，未知留空',initialvalue='' if p is None else str(p))
            if text is None:return
            p=float(text) if text.strip() else None
        self.steps[i]=self.validate_step(a,value,g,p);self.refresh()
    def save_plan(self):
        p=fd.asksaveasfilename(defaultextension='.json')
        if p:Path(p).write_text(json.dumps(dict(steps=self.steps,repeat=int(self.repeat.get())),ensure_ascii=False),encoding='utf8')
    def open_plan(self):
        self.check_idle(); p=fd.askopenfilename(filetypes=[('动作序列','*.json')])
        if p:
            data=json.loads(Path(p).read_text(encoding='utf8'))
            steps=[self.validate_step(*r) for r in data['steps']]
            self.steps=steps;self.repeat.set(data['repeat']);self.refresh()
    def start(self):
        self.check_idle();self.source=self.mode.get();self.c=int(self.channels.get()); self.batch_id=self.batch.get().strip()
        n=int(self.repeat.get())
        if not self.steps or not 1<=n<=100 or not 1<=self.c<=32 or not self.batch_id:raise ValueError('请检查步骤、通道数、循环数和批次')
        if self.source=='模拟' and self.c!=2:raise ValueError('演示信号固定为 2 通道')
        if self.source=='模拟' and any(g not in ('H2','CH4') or p is None for a,s,g,p in self.steps if a=='暴露'):
            raise ValueError('模拟暴露支持 H2 / CH4 和已知 ppm')
        if self.model is not None:
            required=int(self.model['sensors']) if 'sensors' in self.model else self.model['mean'].shape[1]
            if required!=self.c:raise ValueError(f'已选模型需要 {required} 通道，请调整采集通道数')
        if self.source=='实测串口':
            from serial import Serial
            self.ser=Serial(self.port.get().strip(),int(self.baud.get()),timeout=0)
        self.path=HOME/uuid.uuid4().hex; self.path.mkdir()
        self.run=self.steps*n;self.idx=-1;self.rng=np.random.default_rng();self.baseline=None
        (self.path/'sequence.json').write_text(json.dumps(dict(steps=self.steps,repeat=n,batch=self.batch_id,source=self.source),ensure_ascii=False),encoding='utf8')
        self.event('启动');self.next()
    def event(self,text):
        with (self.path/'events.csv').open('a',newline='',encoding='utf8') as f:
            csv.writer(f).writerow([datetime.now().isoformat(),self.idx,text])
    def next(self):
        self.idx+=1
        if self.idx==len(self.run):
            self.stop('序列完成');return
        self.active=False
        a,s,g,p=self.run[self.idx]
        self.event(f'等待 {a} {s}s {g} {p}')
        self.state.set(f'步骤 {self.idx+1}：{a} {g}，请操作设备后点击“确认已切换”')
        if self.source=='模拟':self.confirm()
    def confirm(self):
        if self.run is None or self.active:return
        if self.ser:self.ser.reset_input_buffer()
        self.raw=[];self.buf=bytearray();self.start_time=time.monotonic();self.active=True
        self.event('阶段开始'); self.tick()
    def tick(self):
        self.pending=None
        try:self.update()
        except Exception as e:
            self.stop('采集异常');mb.showerror('采集异常',str(e))
    def update(self):
        a,s,g,p=self.run[self.idx]; elapsed=time.monotonic()-self.start_time
        if self.source=='模拟':
            t=len(self.raw)
            if t<s:self.raw.append((t,synthetic(g,p or 0,t,self.rng)))
            elapsed=len(self.raw)
        elif elapsed<s:
            self.buf.extend(self.ser.read(self.ser.in_waiting))
            if len(self.buf)>65536:raise ValueError('串口缓冲过长，请检查换行和协议')
            while b'\n' in self.buf:
                line,_,self.buf=self.buf.partition(b'\n')
                row=np.asarray([float(v) for v in line.decode('ascii').strip().split(',')])
                if len(row)!=self.c or not np.isfinite(row).all():raise ValueError('串口帧的列数或数值错误')
                self.raw.append((elapsed,row))
        if self.raw:self.draw(self.canvas,[t for t,v in self.raw],np.asarray([v for t,v in self.raw]),s)
        self.state.set(f'{self.source} · 步骤 {self.idx+1}/{len(self.run)} · {a} {g} · {int(elapsed)}/{s} 秒')
        if elapsed>=s:
            self.archive()
            if a=='空气' and self.raw:
                self.baseline=np.mean([v for t,v in self.raw if t>=max(0,s-5)],axis=0)
            if a=='暴露':
                buckets=[[] for _ in range(60)]
                for t,v in self.raw:buckets[int(t)].append(v)
                if not all(buckets):raise ValueError('有缺秒数据。原始记录已保存，此段不能训练或识别')
                curve=np.stack([np.mean(b,axis=0) for b in buckets])
                features = None
                if self.baseline is not None:
                    rg=curve[-5:].mean(axis=0)
                    ratios=[float(a/b) if b else None for a,b in zip(self.baseline,rg)]
                    features=dict(Ra=self.baseline.tolist(),Rg=rg.tolist(),Ra_over_Rg=ratios)
                    (self.path/f'features_{self.idx:03}.json').write_text(json.dumps(features),encoding='utf8')
                self.store(self.path,curve,g,p,self.batch_id,self.source,features,self.idx)
                if self.model is not None:self.classify(curve,self.path,self.idx)
            self.event('阶段完成');self.next()
        else:self.pending=self.root.after(70 if self.source=='模拟' else 100,self.tick)
    def archive(self):
        if self.raw:
            np.savetxt(self.path/f'raw_{self.idx:03}.csv',[[t,*v] for t,v in self.raw],delimiter=',')
    def stop(self,reason='手动停止'):
        if self.run is None:return
        if self.pending:self.root.after_cancel(self.pending)
        if self.active and reason!='序列完成':self.archive()
        self.event(reason);self.run=None;self.pending=None
        if self.ser:self.ser.close();self.ser=None
        self.state.set(reason+' · '+str(self.path))
    def close(self):
        self.stop();self.root.destroy()
    def store(self,folder,x,g,p,b,source,features=None,step=None):
        folder.mkdir(exist_ok=True);key=uuid.uuid4().hex
        np.savetxt(folder/(key+'.csv'),x,delimiter=',',fmt='%.12g')
        row=dict(file=str((folder/(key+'.csv')).relative_to(HOME)),gas=g,ppm=p,batch=b,source=source,c=x.shape[1],features=features,step=step)
        (folder/(key+'.json')).write_text(json.dumps(row,ensure_ascii=False),encoding='utf8')
        self.insert(row)
    def scan(self):
        for path in sorted(HOME.glob('*/*.json')):
            row=json.loads(path.read_text(encoding='utf8'))
            if 'file' in row:self.insert(row)
    def insert(self,r):
        i=len(self.rows);self.rows.append(r)
        self.samples.insert('','end',iid=str(i),values=(r['source'],r['batch'],r['gas'],r['ppm'],r['c'],Path(r['file']).name))
    def demo(self):
        self.check_idle()
        if any(r['source']=='演示样本' for r in self.rows):
            self.msg.set('演示样本已载入，可直接训练');return
        rng=np.random.default_rng(173)
        for b in ['D1','D2','D3']:
            for g in ['H2','CH4']:
                for p in [25,50,100]:
                    for rep in range(2):
                        x=np.stack([synthetic(g,p,t,rng) for t in range(60)])
                        self.store(HOME/'demo',x,g,p,b,'演示样本')
        self.msg.set('36 条模拟样本已载入。训练时选择演示数据，留出 D3。')
    def import_sample(self):
        names=fd.askopenfilenames(filetypes=[('曲线','*.csv *.npz')])
        if not names:return
        g=sd.askstring('参考标签','这些文件共同的已知气体名称')
        if not g:return
        p=sd.askfloat('参考浓度','参考浓度 ppm',minvalue=0)
        if p is None:return
        b=sd.askstring('批次','独立实验批次')
        if not b:return
        c=sd.askinteger('通道','传感器通道数',initialvalue=1,minvalue=1)
        if c is None:return
        xs=[load_curve(Path(n),c)[0].T for n in names]
        for x in xs:self.store(HOME/'imports',x,g,p,b,'导入实测')
    def preview(self,event=None):
        sel=self.samples.selection()
        if sel:
            r=self.rows[int(sel[0])];x=load_curve(HOME/r['file'],r['c'])[0].T
            self.draw(self.preview_canvas,np.arange(60),x,60)
            features=r.get('features')
            self.msg.set('  ·  '.join(f'{key}: '+', '.join('—' if v is None else f'{v:.4g}' for v in vals) for key,vals in features.items()) if features else '本条样本无配套空气基线，显示暴露曲线。')
    def draw(self,cv,t,x,duration):
        cv.delete('all');w=max(140,cv.winfo_width());h=max(100,cv.winfo_height())
        lo,hi=x.min(),x.max()
        cv.create_text(8,3,anchor='nw',text=f'电阻 {lo:.4g}–{hi:.4g} Ω')
        cv.create_text(w-4,h-2,anchor='se',text=f'0–{duration} s')
        for j in range(x.shape[1]):
            color=COLORS[j%len(COLORS)]
            cv.create_text(165+50*j,10,text=f'CH{j+1}',fill=color)
            xy=np.column_stack((10+np.asarray(t)/duration*(w-20),h-20-(x[:,j]-lo)/(hi-lo or 1)*(h-45)))
            if len(xy)>1:cv.create_line(*xy.ravel(),fill=color,width=2)
    def train(self):
        self.check_idle()
        demo=mb.askyesnocancel('训练数据来源','是：仅演示样本。否：仅实测样本。')
        if demo is None:return
        rows=[r for r in self.rows if (r['source']=='演示样本' if demo else r['source'] in ('导入实测','实测串口')) and r['ppm'] is not None and r['gas']!='未知']
        if not rows:raise ValueError('请先建立有气体名、浓度和批次的样本库')
        held=sd.askstring('留出评估批次','输入整批留作测试的批次名：'+', '.join(sorted({r['batch'] for r in rows})),initialvalue='D3' if demo else '')
        if not held:return
        name=self.algorithm.get()
        ext='.npz' if name=='CNN' else '.joblib'
        out=fd.asksaveasfilename(title='保存双任务模型',defaultextension=ext,
                                 filetypes=[(name,'*'+ext)],initialfile=name+ext)
        if out and not out.endswith(ext):raise ValueError('文件后缀应为 '+ext)
        if not out:return
        x=np.stack([load_curve(HOME/r['file'],r['c'])[0] for r in rows])
        # CNN 沿用原接口，其余模型共享相同的批次划分和评估方法。
        args=(x,[r['gas'] for r in rows],np.asarray([r['ppm'] for r in rows]),[r['batch'] for r in rows],held)
        m,cm,mae=fit(*args) if name=='CNN' else fit_algorithm(name,*args)
        m['origin']=np.array('演示' if demo else '实测')
        if name=='CNN':
            np.savez_compressed(out,**m)
        else:
            import joblib
            joblib.dump(m,out,compress=3)
        self.model=m;self.legacy=False;self.modelname=out
        for child in self.matrix.winfo_children():child.destroy()
        for i,name in enumerate(m['classes']):
            ttk.Label(self.matrix,text=str(name)).grid(row=0,column=i+1)
            ttk.Label(self.matrix,text=str(name)).grid(row=i+1,column=0)
            for j,count in enumerate(cm[i]):
                ttk.Label(self.matrix,text=str(count),padding=5,relief='ridge').grid(row=i+1,column=j+1)
        self.msg.set(f'{name} · 留出 {held} · 混淆矩阵 行=实际 列=预测 · 准确率 {cm.trace()/cm.sum():.1%}\n浓度 MAE (ppm)：'+str(dict(zip(m['classes'].tolist(),np.round(mae,2).tolist()))))
        Path(out+'.evaluation.json').write_text(json.dumps(dict(algorithm=name,batch=held,classes=m['classes'].tolist(),matrix=cm.tolist(),mae_ppm=mae),ensure_ascii=False),encoding='utf8')
    def select(self):
        self.check_idle()
        p=fd.askopenfilename(filetypes=[('模型','*.npz *.pt *.joblib')])
        if not p:return
        if p.endswith('.joblib'):
            # joblib 反序列化可以执行代码，仅接受可信模型。
            if not mb.askyesno('确认来源','加载 joblib 文件可能执行代码。确定文件由自己训练或来自可信来源？'):return
            import joblib
            m=joblib.load(p)
            if m.get('algorithm') not in NAMES:raise ValueError('模型格式不匹配')
            self.model=m;self.legacy=False;self.modelname=p
            self.msg.set('已选择 '+Path(p).name)
            return
        legacy=True
        if p.endswith('.npz'):
            with np.load(p,allow_pickle=False) as f:
                if 'pm' in f:
                    m=dict(f);legacy=False
        if legacy:m=parameters(p)
        self.model=m;self.legacy=legacy;self.modelname=p
        self.msg.set('已选择 '+Path(p).name)
    def classify(self,x,folder,step=None):
        m=self.model
        if self.legacy:
            prob=predict(m,x.T[None]);i=prob.argmax();ppm=None
        else:
            fn=infer_algorithm if 'algorithm' in m else infer
            ids,probs,est=fn(m,x.T[None]);i=ids[0];ppm=float(est[0]);prob=probs[0]
        result=dict(step=step,model=self.modelname,gas=str(m['classes'][i]),ppm=ppm,model_origin=str(m.get('origin','旧分类模型')),scores=dict(zip(m['classes'].tolist(),prob.tolist())))
        file=folder/('prediction_'+uuid.uuid4().hex+'.json')
        file.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
        self.msg.set(f"{result['model_origin']}模型 · 预测 {result['gas']} · "+('仅分类' if ppm is None else f'{ppm:.2f} ppm')+' · '+str({c:round(float(v),3) for c,v in result['scores'].items()}))
    def recognize(self):
        if self.model is None:self.select()
        if self.model is None:return
        p=fd.askopenfilename(title='新曲线',filetypes=[('曲线','*.csv *.npz')])
        if not p:return
        c=int(self.model['sensors']) if 'sensors' in self.model else self.model['mean'].shape[1]
        x=load_curve(Path(p),c)[0].T
        folder=HOME/uuid.uuid4().hex;folder.mkdir()
        np.savetxt(folder/'curve.csv',x,delimiter=',')
        self.classify(x,folder);self.draw(self.preview_canvas,np.arange(60),x,60)

if __name__=='__main__':
    root=Tk()
    root.report_callback_exception=lambda typ,e,tb:mb.showerror('操作提示',str(e))
    Lab(root);root.mainloop()

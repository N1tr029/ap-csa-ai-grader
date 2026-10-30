"""Build revision-3 poster walkthrough from saved evidence. Requires macOS say, Pillow, FFmpeg.

Run: python build_walkthrough_v3.py --assets ../video-assets --output ../../
All narration is synthetic; no model inference is performed by this build.
"""
import argparse, json, math, subprocess
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont

SCENES=[
('The preliminary finding','poster',[
'This is the AP CSA AI Grader milestone for Hassan Ahmed, Shiraaz Sayeed, and Kavi Ghandam, with synthetic narration.',
'Our automatic JEV grader matched seventy five of eighty one individual rubric points on a separate check.',
'But only four of nine complete response scores matched College Board.',
'That gap is our strongest preliminary finding.'
]),
('A simple automatic grading workflow','method',[
'The model receives the official question, literal student Java, and the rubric criteria with their exceptions.',
'It makes one binary probability prediction for each of nine points.',
'Python awards a point above the fixed threshold and adds the total.',
'Student code never executes, and reference scores never enter prediction requests.'
]),
('Known-example fitting is not a separate test','fit',[
'We tried three profiles on ten already known twenty twenty two responses.',
'The guide profile initially matched five of ten totals.',
'Fitting one shared probability threshold of zero point three six raised that to seven of ten.',
'This is training replay through threshold fitting, and two matching totals hide cancelling point errors.'
]),
('The separate nine-response check','results',[
'We then froze the model release, guide, and threshold before a separate twenty nineteen check.',
'All nine predictions were committed before opening the published scores.',
'The result was four of nine exact totals, seventy five of eighty one correct points, and no invalid outputs.',
'Eight totals were within one, which is a different metric from an exact match.'
]),
('From proposal to professor feedback','proposal',[
'Our proposal asked what evidence establishes the reliability of AI generated code.',
'We narrowed that question to reproducing official AP rubric scores.',
'The professor warned us to preserve enough exams to test whether the model works.',
'We therefore use older development cases while keeping the twenty twenty three test and twenty twenty six trial reserved.'
]),
('Limits and the next test','next',[
'Handwriting was visually transcribed; automated recognition and general score deductions are not implemented.',
'These selected public samples have unknown pretraining exposure and do not establish reliable exam grading.',
'Next, test rubric exceptions and permitted syntax variants, then freeze the scorer before a new older cohort.',
'Previously scored responses stay consumed, with every failure retained.'
])
]

def run(*a):return subprocess.run(a,check=True,capture_output=True,text=True).stdout

def duration(p):return float(run('ffprobe','-v','error','-show_entries','format=duration','-of','default=nw=1:nk=1',str(p)).strip())

def font(s,b=False,mono=False):return ImageFont.truetype('/System/Library/Fonts/'+('Menlo.ttc' if mono else 'Supplemental/Arial Bold.ttf' if b else 'Supplemental/Arial.ttf'),s)

def wrap(d,text,x,y,width,f,color='#173c3a',gap=10):
 line='';lines=[]
 for w in text.split():
  candidate=(line+' '+w).strip()
  if d.textlength(candidate,font=f)>width and line:lines.append(line);line=w
  else:line=candidate
 if line:lines.append(line)
 for line in lines:d.text((x,y),line,font=f,fill=color);y+=f.size+gap
 return y

def fit(im,size):
 ratio=min(size[0]/im.width,size[1]/im.height)
 return im.resize((round(im.width*ratio),round(im.height*ratio)),Image.Resampling.LANCZOS)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--assets',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
 a.output.mkdir(parents=True,exist_ok=True);work=a.output/'build';work.mkdir(exist_ok=True)
 poster=Image.open(a.assets/'poster-final.png').convert('RGB');chart=Image.open(a.assets/'separate_scores.png').convert('RGB')
 subtitle=[];timeline=[];files=[];audio=[];position=0
 for n,(title,kind,sentences) in enumerate(SCENES,1):
  im=Image.new('RGB',(1920,1080),'#f8faf7');d=ImageDraw.Draw(im)
  d.text((70,32),'AP CSA AI Grader | Milestone revision 3',font=font(29,True),fill='#173c3a')
  d.text((1430,36),'Synthetic narration',font=font(24),fill='#5c6f6b');d.text((1790,32),f'{n}/6',font=font(24),fill='#5c6f6b')
  d.text((70,105),title,font=font(48,True),fill='#173c3a')
  if kind=='poster':
   p=fit(poster,(1770,745));im.paste(p,((1920-p.width)//2,180))
  elif kind=='results':
   d.text((100,205),'Separate: 4/9 exact totals | 75/81 points | 0 invalid',font=font(43,True),fill='#087f73')
   p=fit(chart,(1720,520));im.paste(p,((1920-p.width)//2,310))
   d.text((100,865),'All predictions saved before reference scores were opened.',font=font(32),fill='#173c3a')
  elif kind=='case':
   rows=[('Saved official criterion, 2019 Q3 point 4','Adds delimiters into ArrayList in original order'),('Literal code, Q3 B line 8','delims.add(tokens[i]);'),('Saved native JEV answer','P(earned) = 0.35   |   threshold = 0.36   |   deny'),('Explicit official commentary','Point 4 earned; traversal is assessed separately.')]
   y=215
   for label,value in rows:
    d.text((100,y),label,font=font(29,True),fill='#087f73');y=wrap(d,value,100,y+45,1690,font(39,False,label.startswith('Literal')))+42
  else:
   rows={
    'method':[('INPUT','Official question + policy + literal Java'),('DECISION','One direct model decision per rubric point'),('TOTAL','Validate nine decisions, then add awards'),('EVIDENCE','Save request, raw output and point audit')],
    'fit':[('Known ten: default threshold','5/10 exact totals; 84/90 correct points'),('Known ten: fitted threshold 0.36','7/10 exact totals; 83/90 correct points'),('ROLE','TRAINING REPLAY / same-data threshold fitting'),('POINT AUDIT','Two matching totals contain cancelling errors')],
    'proposal':[('PROPOSAL','AI code reliability narrowed to AP rubric scoring'),('PROFESSOR FEEDBACK','Preserve enough exams for independent evaluation'),('RESPONSE','Older development cases; 2023 and 2026 reserved'),('BOUNDARY','The 2019 check is consumed; next cohort must be new')],
    'next':[('LIMIT','Manual transcription; no automated OCR'),('LIMIT','Public samples; pretraining exposure unknown'),('LIMIT','General score deductions are not assessed'),('NEXT','Test exceptions and syntax; freeze before new data')]
   }[kind];y=220
   for label,value in rows:
    d.text((100,y),label,font=font(29,True),fill='#087f73');y=wrap(d,value,100,y+47,1700,font(42))+42
  d.rectangle((0,944,1920,1080),fill='#173c3a');im.save(work/f'scene-{n}.png')
  for k,sentence in enumerate(sentences,1):
   stem=f'{n:02d}-{k:02d}';txt=work/(stem+'.txt');txt.write_text(sentence);aiff=work/(stem+'.aiff');wav=work/(stem+'.wav');frame=work/(stem+'.png')
   run('say','-v','Samantha','-r','170','-f',str(txt),'-o',str(aiff));length=math.ceil((duration(aiff)+.18)*24)/24
   run('ffmpeg','-v','error','-y','-i',str(aiff),'-af','apad','-t',str(length),'-ar','48000','-ac','1',str(wav))
   segment=im.copy();dd=ImageDraw.Draw(segment);end=wrap(dd,sentence,85,968,1730,font(33),'white',8)
   if end>1080:raise ValueError('Caption overflow: '+stem)
   segment.save(frame);subtitle.append((position,position+length,sentence));timeline.append({'scene':n,'start':position,'end':position+length,'text':sentence});position+=length;files.append((frame,length));audio.append(wav)
 def stamp(t):
  ms=round(t*1000);return f'{ms//3600000:02d}:{ms//60000%60:02d}:{ms//1000%60:02d},{ms%1000:03d}'
 srt=a.output/'AP_CSA_Walkthrough_v3.srt';srt.write_text(''.join(f'{i}\n{stamp(x)} --> {stamp(y)}\n{s}\n\n' for i,(x,y,s) in enumerate(subtitle,1)))
 (work/'audio.ffconcat').write_text('ffconcat version 1.0\n'+''.join(f"file '{p}'\n" for p in audio))
 (work/'video.ffconcat').write_text('ffconcat version 1.0\n'+''.join(f"file '{p}'\nduration {d:.8f}\n" for p,d in files)+f"file '{files[-1][0]}'\n")
 run('ffmpeg','-v','error','-y','-f','concat','-safe','0','-i',str(work/'audio.ffconcat'),'-c','copy',str(work/'narration.wav'))
 target=a.output/'AP_CSA_Milestone_Walkthrough_v3.mp4'
 run('ffmpeg','-v','error','-y','-f','concat','-safe','0','-i',str(work/'video.ffconcat'),'-i',str(work/'narration.wav'),'-i',str(srt),'-map','0:v','-map','1:a','-map','2:s','-r','24','-c:v','libx264','-preset','fast','-crf','22','-pix_fmt','yuv420p','-c:a','aac','-b:a','128k','-c:s','mov_text','-metadata:s:s:0','language=eng','-metadata','comment=Synthetic macOS Samantha narration. JEV development-fit and separate transfer evidence.','-t',str(position),'-movflags','+faststart',str(target))
 (a.output/'walkthrough_timeline_v3.json').write_text(json.dumps({'duration_seconds':position,'voice':'macOS Samantha, synthetic','rate_words_per_minute':170,'segments':timeline},indent=2)+'\n')
 (a.output/'Walkthrough_Script_v3.txt').write_text('AP CSA AI Grader - milestone revision 3\nSynthetic narration: macOS Samantha, 170 words/minute.\n\n'+'\n\n'.join(t+'\n'+' '.join(s) for t,k,s in SCENES)+'\n')
 print(json.dumps({'video':str(target),'seconds':position,'captions':len(subtitle)}))
if __name__=='__main__':main()

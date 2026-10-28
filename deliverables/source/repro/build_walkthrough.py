"""Build a captioned poster walkthrough using macOS synthetic narration.

Requires Pillow, macOS `say`, and FFmpeg/FFprobe. No account or API key.
Use --assets pointing at the directory containing poster-final.png and viewer screenshots.
"""
import argparse
import json
import math
import subprocess
import textwrap
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

SCENES = [
    ('The finding', 'intro', [
        'This is the AP CSA AI Grader milestone for Hassan Ahmed, Shiraaz Sayeed, and Kavi Ghandam, with synthetic narration.',
        'The main finding is that a small local model matched only one of nine official scores.',
        'The prototype helps inspect grading failures, while every consequential grade still needs human review.'
    ]),
    ('How the experiment works', 'method', [
        'AP rubrics award partial credit and tolerate some syntax errors, so compilation alone cannot determine the grade.',
        'We used three released question one responses for development and nine question two through four responses for evaluation.',
        'Qwen three, four B, runs locally with no API key.',
        'It returns nine point decisions, and Python calculates the total.'
    ]),
    ('The project in use', 'viewer', [
        'This is the actual offline results viewer.',
        'It compares saved model predictions with official human scores and exposes the point decisions behind each total.',
        'Labels and official commentary never enter the model requests.'
    ]),
    ('What changed with AP policy', 'results', [
        'We compared the same model and rubric with and without general AP scoring policy.',
        'Policy improved point accuracy from fifty eight to sixty six point seven percent.',
        'Average score error fell from three point seven eight to three points out of nine.',
        'Exact agreement stayed at one of nine in both conditions.'
    ]),
    ('A confident mistake: Q3 B', 'case', [
        'Question three B shows the problem clearly.',
        'The official score is six, but both prompts produce zero.',
        'With policy, every point reports ninety five percent confidence and no review trigger fires.',
        'The model rejects a valid loop and removes credit for construction because of a rank error assessed elsewhere.'
    ]),
    ('Limits and the next test', 'next', [
        'Five of six unflagged policy grades were wrong.',
        'These nine selected public responses cannot establish reliability, and prior model exposure is possible.',
        'Next, we will verify source labels, add fresh responses, and test harmless syntax edits and per criterion prompting.',
        'Our class survey connection is whether confident AI output hides incorrect individual decisions.'
    ]),
]

def run(*args):
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout

def duration(path):
    return float(run('ffprobe','-v','error','-show_entries','format=duration','-of','default=nw=1:nk=1',str(path)).strip())

def font(size,bold=False,mono=False):
    name = 'Menlo.ttc' if mono else ('Supplemental/Arial Bold.ttf' if bold else 'Supplemental/Arial.ttf')
    return ImageFont.truetype('/System/Library/Fonts/'+name,size)

def fit(image,size):
    ratio=min(size[0]/image.width,size[1]/image.height)
    return image.resize((round(image.width*ratio),round(image.height*ratio)),Image.Resampling.LANCZOS)

def draw_wrap(d, text, x, y, width, f, fill='#173c3a', gap=10):
    words=text.split();lines=[];line=''
    for word in words:
        cand=(line+' '+word).strip()
        if d.textlength(cand,font=f)>width and line:lines.append(line);line=word
        else:line=cand
    if line:lines.append(line)
    for line in lines:
        d.text((x,y),line,font=f,fill=fill);y+=f.size+gap
    return y

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--assets',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();assets=args.assets;out=args.output;out.mkdir(parents=True,exist_ok=True)
    work=out/'build';work.mkdir(exist_ok=True)
    poster=Image.open(assets/'poster-final.png').convert('RGB')
    viewer=Image.open(assets/'video-work/viewer-overview.png').convert('RGB')
    detail=Image.open(assets/'video-work/viewer-case-detail.png').convert('RGB')
    subtitle=[];timeline=[];audio_files=[];image_files=[];position=0.0
    for scene_no,(title,kind,sentences) in enumerate(SCENES,1):
        base=Image.new('RGB',(1920,1080),'#f8faf7');d=ImageDraw.Draw(base)
        d.text((70,32),'AP CSA AI Grader',font=font(29,True),fill='#173c3a')
        d.text((1370,36),'Synthetic narration',font=font(24),fill='#5c6f6b')
        d.text((70,98),title,font=font(48,True),fill='#173c3a')
        if kind=='intro':
            im=fit(poster,(1770,760));base.paste(im,((1920-im.width)//2,178))
        elif kind=='method':
            y=230
            for label,value in [('Development','3 responses from 2025 Q1'),('Evaluation','9 responses from 2025 Q2-Q4'),('Comparison','Rubric only vs. rubric + AP scoring policy'),('Output','9 point decisions; Python computes the total')]:
                d.text((100,y),label,font=font(34,True),fill='#087f73');y=draw_wrap(d,value,100,y+55,1730,font(42))+45
        elif kind=='viewer':
            im=fit(viewer.crop((0,0,1200,635)),(1740,720));base.paste(im,((1920-im.width)//2,190))
        elif kind=='results':
            d.text((100,192),'Both prompts: 1 / 9 exact scores',font=font(42,True),fill='#173c3a')
            im=fit(poster.crop((64,405,1186,780)),(1720,575));base.paste(im,((1920-im.width)//2,260))
            d.text((100,858),'MAE: 3.78 to 3.00 / 9     Point accuracy: 58.0% to 66.7%',font=font(34),fill='#173c3a')
        elif kind=='case':
            d.text((100,185),'Official 6/9     Model 0/9     Confidence 0.95     Unflagged',font=font(36,True),fill='#087f73')
            im=fit(detail.crop((34,40,1168,440)),(1720,575));base.paste(im,((1920-im.width)//2,265))
            d.text((100,866),'Saved viewer excerpt. Rubric points p1-p4 shown.',font=font(28),fill='#5c6f6b')
        else:
            y=220
            for text in ['5 of 6 unflagged AP-policy totals were wrong.','Nine public responses do not establish reliability.','Next: fresh labels, harmless syntax edits, per-criterion prompts.','Class connection: when can confident AI be wrong?']:
                y=draw_wrap(d,text,100,y,1690,font(43,True if y==220 else False))+52
        # A stable caption area remains separate from the evidence.
        d.rectangle((0,944,1920,1080),fill='#173c3a')
        d.text((1790,32),f'{scene_no}/6',font=font(24),fill='#5c6f6b')
        for sentence_no,sentence in enumerate(sentences,1):
            stem=f'{scene_no:02d}-{sentence_no:02d}'
            aiff=work/(stem+'.aiff');wav=work/(stem+'.wav');frame=work/(stem+'.png')
            txt=work/(stem+'.txt');txt.write_text(sentence)
            run('say','-v','Samantha','-r','165','-f',str(txt),'-o',str(aiff))
            speech=duration(aiff)
            # Pad briefly between captions, then quantize each segment to video frames.
            length=math.ceil((speech+.18)*24)/24
            run('ffmpeg','-v','error','-y','-i',str(aiff),'-af','apad','-t',str(length),'-ar','48000','-ac','1',str(wav))
            image=base.copy();dd=ImageDraw.Draw(image)
            draw_wrap(dd,sentence,85,968,1730,font(34),fill='white',gap=8)
            image.save(frame)
            subtitle.append((position,position+length,sentence));timeline.append({'scene':scene_no,'title':title,'start':position,'end':position+length,'text':sentence})
            position+=length;audio_files.append(wav);image_files.append((frame,length))
    def stamp(t):
        ms=round(t*1000);return f'{ms//3600000:02d}:{ms//60000%60:02d}:{ms//1000%60:02d},{ms%1000:03d}'
    srt=out/'AP_CSA_Walkthrough.srt'
    srt.write_text(''.join(f'{i}\n{stamp(a)} --> {stamp(b)}\n{s}\n\n' for i,(a,b,s) in enumerate(subtitle,1)).rstrip()+'\n')
    (work/'audio.ffconcat').write_text('ffconcat version 1.0\n'+''.join(f"file '{p.as_posix()}'\n" for p in audio_files))
    (work/'video.ffconcat').write_text('ffconcat version 1.0\n'+''.join(f"file '{p.as_posix()}'\nduration {n:.8f}\n" for p,n in image_files)+f"file '{image_files[-1][0].as_posix()}'\n")
    run('ffmpeg','-v','error','-y','-f','concat','-safe','0','-i',str(work/'audio.ffconcat'),'-c','copy',str(work/'narration.wav'))
    target=out/'AP_CSA_Milestone_Walkthrough.mp4'
    run('ffmpeg','-v','error','-y','-f','concat','-safe','0','-i',str(work/'video.ffconcat'),'-i',str(work/'narration.wav'),'-i',str(srt),'-map','0:v','-map','1:a','-map','2:s','-r','24','-c:v','libx264','-preset','medium','-crf','21','-pix_fmt','yuv420p','-c:a','aac','-b:a','128k','-c:s','mov_text','-metadata:s:s:0','language=eng','-metadata','comment=Synthetic narration by macOS Samantha. Measured local-model pilot.','-t',str(position),'-movflags','+faststart',str(target))
    (out/'walkthrough_timeline.json').write_text(json.dumps({'duration_seconds':position,'voice':'macOS Samantha, synthetic','rate_words_per_minute':165,'segments':timeline},indent=2)+'\n')
    (out/'Walkthrough_Script.txt').write_text('AP CSA AI Grader - poster walkthrough\nSynthetic narration: macOS Samantha, 165 words/minute.\n\n'+ '\n\n'.join(title+'\n'+' '.join(sentences) for title,_,sentences in SCENES)+'\n')
    print(json.dumps({'video':str(target),'duration_seconds':position,'caption_count':len(subtitle)}))

if __name__=='__main__':main()

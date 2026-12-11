#!/usr/bin/env python3
import re, subprocess, sys
files=subprocess.check_output(['git','ls-files','src/*.c','src/**/*.c','include/*.h','include/**/*.h','src/**/*.h']).decode().split()
doc=re.compile(r'/\*\*((?:(?!\*/).)*?)\*/\s*\n((?:[^;{/]|/(?!\*))*?)\(([^()]*(?:\([^()]*\)[^()]*)*)\)\s*[;{]',re.S)
bad=0
for f in files:
    s=open(f).read()
    for m in doc.finditer(s):
        body,head,args=m.groups()
        if '\n\n' in head or '#' in head or '}' in head or 'typedef' in head: continue
        dp=re.findall(r'@param(?:\[\w+\])?\s+(\w+)',body)
        if not dp: continue
        a=args.strip()
        if a in('void',''): names=[]
        else:
            names=[]
            for p in re.split(r',(?![^(]*\))',a):
                p=p.strip()
                if p=='...': names.append('...'); continue
                fm=re.search(r'\(\s*\*\s*(\w+)\s*\)',p)
                if fm: names.append(fm.group(1)); continue
                mm=re.search(r'(\w+)\s*(\[[^\]]*\])*\s*$',p)
                names.append(mm.group(1) if mm else p)
        nn=[n for n in names if n!='...']
        if dp!=nn:
            bad+=1
            print(f"{f}:{s.count(chr(10),0,m.start(2))+1}: doc {dp} vs sig {nn}")
orph=re.compile(r'/\*\*(?:(?!\*/).)*?\*/\s*/\*\*',re.S)
for f in files:
    s=open(f).read()
    for m in orph.finditer(s):
        bad+=1
        print(f"{f}:{s.count(chr(10),0,m.start())+1}: docblock not attached to a declaration")
if bad:
    print(f"docblocks: {bad} stale; fix the @param list or move the block onto its function", file=sys.stderr)
    sys.exit(1)

import json,glob,os,datetime
fs=glob.glob('/mnt/f/BFS_figure3_reference_options_20260923/scenes/*/complete.json')
s=[json.load(open(f))['seconds'] for f in fs]; m=[os.stat(f).st_mtime for f in fs]
print(len(fs),'scene-seconds sum',round(sum(s)),'max',round(max(s)),'first',datetime.datetime.fromtimestamp(min(m)),'last',datetime.datetime.fromtimestamp(max(m)))
print(os.listdir('/mnt/f/BFS_figure3_reference_options_20260923/analysis'))

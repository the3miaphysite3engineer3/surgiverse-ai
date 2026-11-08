# -*- coding: utf-8 -*-
"""Caption-availability + channel check for the shortlist of holdout candidates.
A narrated real-surgery video has usable captions; lectures/animations often
have generic subs. Output: per candidate: has_en_subs: yes/no, auto-generated?"""
import os
import sys

from yt_dlp import YoutubeDL

SHORTLIST = [
    ("myringotomy", "ryb93wi_8Cs"),      # EON MEDITECH
    ("tympanoplasty", "_CrqNOmdmtI"),    # Vik Veer - Ear Perforation Surgery Explained
    ("stapedectomy", "0uK_mOaV1o4"),     # Vik Veer - otosclerosis
    ("septoplasty", "UU_aEMx9bRM"),      # Snot Doc
    ("tonsillectomy", "M1fenUbXCfQ"),
    ("adenoidectomy", "oSRtTclbtsE"),    # Children's Colorado
    ("adenoidectomy-alt", "JDGTj9cIO2U"),  # Gene Liu MD
    ("cochlear-implant", "mK-0t7fCC4U"), # Guy's & St Thomas
    ("pituitary", "wU2dkh7gtus"),
    ("FESS", "4lWB-WXh7F8"),             # Jonathan Mills MD
    ("menieres-laby", "PL7eOQcCp6o"),    # Incredible Anyway personal story
    ("tracheostomy", "2-GtlrpCDns"),
    ("btaha", "gZGx1D9gX-A"),            # Joe Manjaly
    ("branchial-cyst", "UzsbJ0XaS6M"),
    ("parotidectomy", "oXW0NhludBE"),    # LarianMD
    ("supraglottoplasty", "N0l9XLyvAf8"),
    ("zenker", "KTFkFxtpkOE"),
    ("eustachian-dilation", "IDIF4a9jfKQ"),
]

OPT = {"quiet": True, "no_warnings": True, "skip_download": True,
       "noplaylist": True,
       "extract_flat": False}

with YoutubeDL(OPT) as ydl:
    for fam, vid in SHORTLIST:
        try:
            info = ydl.extract_info(f"https://www.youtube.com/watch?v={vid}",
                                    download=False)
            subs = list((info.get("subtitles") or {}).keys())
            autos = list((info.get("automatic_captions") or {}).keys())
            en_auto = any(k.startswith("en") for k in autos)
            en_sub = any(k.startswith("en") for k in subs)
            print(f"{fam:22s} {vid}  dur={info.get('duration')}s  "
                  f"subs={subs[:2]} en_auto={'yes' if en_auto else '-'} "
                  f"chan={str(info.get('channel') or '')[:40]}")
        except Exception as ex:
            print(f"{fam:22s} {vid}  FAILED: {str(ex)[:80]}")

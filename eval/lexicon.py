import os
import copy
import glob
import json
import numpy as np
import shutil

from tqdm import tqdm
from shapely.geometry import Point, LineString

# Try to use faster C implementation of Levenshtein distance
try:
    from Levenshtein import distance as levenshtein_distance
    LEVENSHTEIN_AVAILABLE = True
except ImportError:
    import editdistance as ed
    LEVENSHTEIN_AVAILABLE = False

def find_match_word(rec_str, lexicon, pair):
    """
    在词表中查找与给定字符串最匹配的词（优化版本）

    Args:
        rec_str: 待识别的字符串
        lexicon: 词表列表
        pair: 词表对（用于映射）

    Returns:
        (match_word, match_dist): 匹配的词及其归一化编辑距离
    """
    rec_str = rec_str.upper()

    # 空词表处理
    if not lexicon:
        return '', 1000

    # 使用C扩展的Levenshtein距离（10-100倍加速）
    if LEVENSHTEIN_AVAILABLE:
        # 批量计算所有距离（C实现优化）
        lexicon_upper = [w.upper() for w in lexicon]

        # 使用列表推导批量计算（比循环更快）
        distances = [
            levenshtein_distance(rec_str, word)
            for word in lexicon_upper
        ]

        # 归一化并找最小值
        norm_distances = [
            d / max(len(word), len(rec_str), 1)
            for d, word in zip(distances, lexicon_upper)
        ]

        min_idx = min(range(len(norm_distances)), key=lambda i: norm_distances[i])
        match_dist = norm_distances[min_idx]
        matched_word = lexicon_upper[min_idx]

    else:
        # 回退到原始实现（纯Python）
        match_word = ''
        match_dist = 1000
        for word in lexicon:
            word = word.upper()
            ed_dist = ed.eval(rec_str, word)
            norm_ed_dist = ed_dist / max(len(word), len(rec_str), 1)
            if norm_ed_dist < match_dist:
                match_dist = norm_ed_dist
                match_word = word
        matched_word = match_word

    # 从pair中获取对应的GT词（如果提供）
    if pair:
        return pair.get(matched_word, matched_word), match_dist
    else:
        return matched_word, match_dist

def read_gt(gt_folder, IS_WORDSPOTTING):
    gts = glob.glob(f"{gt_folder}/*.txt")
    gts.sort()

    gt_dict = {}
    for i in gts:
        lines = open(i, "r").readlines()
        imid = int(os.path.basename(i)[:-4])
        points = []
        recs = []
        dontcares = []
        for line in lines:
            if not line: 
                continue

            line_split = line.strip().split(",####")

            dontcare = False
            rec = line_split[1]
            if rec == "###":
                dontcare = True
            else:
                if IS_WORDSPOTTING:
                    if include_in_dictionary(rec) == False: 
                        dontcare = True
                    else:
                        rec = norm_transcription(rec)

            coords = line_split[0]
            coords = coords.split(",")
            coords = [int(ele) for ele in coords]
            center_pt = poly_center(coords)
            center_pt = Point(center_pt[0], center_pt[1])
            
            points.append(center_pt)
            recs.append(rec)
            dontcares.append(dontcare)
            matched = [0] * len(recs)

        gt_dict[imid] = [points, recs, matched, dontcares]

    return gt_dict

def read_lexicon(lexicon_path):
    if lexicon_path == '':
        return {}
    
    if lexicon_path.endswith('.txt'):
        lexicon = open(lexicon_path, 'r').read().splitlines()
        lexicon = [ele.strip() for ele in lexicon]
    else:
        lexicon = {}
        lexicon_dir = os.path.dirname(lexicon_path)
        num_file = len(os.listdir(lexicon_dir))
        assert(num_file % 2 == 0)
        for i in range(num_file // 2):
            lexicon_path_ = lexicon_path + f'{i+1:d}.txt'
            lexicon[i] = read_lexicon(lexicon_path_)
    return lexicon

def read_pair(pair_path):
    if pair_path == '':
        return {}

    if pair_path.endswith('.txt'):
        pair_lines = open(pair_path, 'r').read().splitlines()
        pair = {}
        for line in pair_lines:
            line = line.strip()
            words = [word for word in line.split(' ') if word != '']
            if len(words) % 2 == 0:
                word = ' '.join(words[:len(words)//2])
                word = word.upper()
                word_gt = ' '.join(words[len(words)//2:])
                pair[word] = word_gt
            else:
                word = words[0].upper()
                word_gt = ' '.join(words[1:])
                pair[word] = word_gt
    else:
        pair = {}
        pair_dir = os.path.dirname(pair_path)
        num_file = len(os.listdir(pair_dir))
        assert(num_file % 2 == 0)
        for i in range(num_file // 2):
            pair_path_ = pair_path + f'{i+1:d}.txt'
            pair[i] = read_pair(pair_path_)
    return pair    

def poly_center(poly_pts):
    poly_pts = np.array(poly_pts).reshape(-1, 2)
    num_points = poly_pts.shape[0]
    line1 = LineString(poly_pts[int(num_points/2):])
    line2 = LineString(poly_pts[:int(num_points/2)])
    mid_pt1 = np.array(line1.interpolate(0.5, normalized=True).coords[0])
    mid_pt2 = np.array(line2.interpolate(0.5, normalized=True).coords[0])
    return (mid_pt1 + mid_pt2) / 2

### official code
def include_in_dictionary(transcription):
    #special case 's at final
    if transcription[len(transcription)-2:]=="'s" or transcription[len(transcription)-2:]=="'S":
        transcription = transcription[0:len(transcription)-2]
    #hypens at init or final of the word
    transcription = transcription.strip('-');
    specialCharacters = str("'!?.:,*\"()·[]/");
    for character in specialCharacters:
        transcription = transcription.replace(character,' ')
    transcription = transcription.strip()
    if len(transcription) != len(transcription.replace(" ","")) :
        return False;
    if len(transcription) < 3:
        return False;
    notAllowed = str("×÷·");
    range1 = [ ord(u'a'), ord(u'z') ]
    range2 = [ ord(u'A'), ord(u'Z') ]
    range3 = [ ord(u'À'), ord(u'ƿ') ]
    range4 = [ ord(u'Ǆ'), ord(u'ɿ') ]
    range5 = [ ord(u'Ά'), ord(u'Ͽ') ]
    range6 = [ ord(u'-'), ord(u'-') ]
    for char in transcription :
        charCode = ord(char)
        if(notAllowed.find(char) != -1):
            return False
        valid = ( charCode>=range1[0] and charCode<=range1[1] ) or ( charCode>=range2[0] and charCode<=range2[1] ) or ( charCode>=range3[0] and charCode<=range3[1] ) or ( charCode>=range4[0] and charCode<=range4[1] ) or ( charCode>=range5[0] and charCode<=range5[1] ) or ( charCode>=range6[0] and charCode<=range6[1] )
        if valid == False:
            return False
    return True
    
def norm_transcription(transcription):
    #special case 's at final
    if transcription[len(transcription)-2:]=="'s" or transcription[len(transcription)-2:]=="'S":
        transcription = transcription[0:len(transcription)-2]
    #hypens at init or final of the word
    transcription = transcription.strip('-');            
    specialCharacters = str("'!?.:,*\"()·[]/");
    for character in specialCharacters:
        transcription = transcription.replace(character,' ')
    transcription = transcription.strip()
    transcription = ' '.join(transcription.lower().split())
    return transcription


def get_lexicon_path(gt_root, lexicon_type, dataset_name):
    if 'totaltext' in dataset_name.lower():
        IS_WORDSPOTTING = True
        lexicon_paths = ['', f'{gt_root}/lexicons/totaltext/weak_voc_new.txt', ]
        pair_paths = ['', f'{gt_root}/lexicons/totaltext/weak_voc_pair_list.txt', ]
        lexicon_type = 1 if lexicon_type >=1 else 0
    elif 'ctw1500' in dataset_name.lower():
        IS_WORDSPOTTING = False
        lexicon_paths = ['', f'{gt_root}/lexicons/ctw1500/weak_voc_new.txt', ]
        pair_paths = ['', f'{gt_root}/lexicons/ctw1500/weak_voc_pair_list.txt', ]
        lexicon_type = 1 if lexicon_type >=1 else 0
    elif 'icdar2013' in dataset_name.lower():
        IS_WORDSPOTTING = False
        lexicon_paths = [
            f'{gt_root}/lexicons/ic13/GenericVocabulary_new.txt',
            f'{gt_root}/lexicons/ic13/ch2_test_vocabulary_new.txt',
            f'{gt_root}/lexicons/ic13/new_strong_lexicon/new_voc_img_',
        ]
        pair_paths = [
            f'{gt_root}/lexicons/ic13/GenericVocabulary_pair_list.txt',
            f'{gt_root}/lexicons/ic13/ch2_test_vocabulary_pair_list.txt',
            f'{gt_root}/lexicons/ic13/new_strong_lexicon/pair_voc_img_',
        ]
        lexicon_type = lexicon_type
    elif 'icdar2015' in dataset_name.lower():
        IS_WORDSPOTTING = False
        lexicon_paths = [
            f'{gt_root}/lexicons/ic15/GenericVocabulary_new.txt',
            f'{gt_root}/lexicons/ic15/ch4_test_vocabulary_new.txt',
            f'{gt_root}/lexicons/ic15/new_strong_lexicon/new_voc_img_',
        ]
        pair_paths = [
            f'{gt_root}/lexicons/ic15/GenericVocabulary_pair_list.txt',
            f'{gt_root}/lexicons/ic15/ch4_test_vocabulary_pair_list.txt',
            f'{gt_root}/lexicons/ic15/new_strong_lexicon/pair_voc_img_',
        ]
        lexicon_type = lexicon_type
    else:
        raise ValueError(f'No lexicon info for dataset {dataset_name}')
    
    return lexicon_paths, pair_paths, IS_WORDSPOTTING, lexicon_type

def is_need_ignore(rec, is_wordspotting):
    dontcare = False
    if rec == "###":
        dontcare = True
    if is_wordspotting:
        if include_in_dictionary(rec) == False: 
            dontcare = True
            
    return dontcare
"""Repair the reported clues and stage the shared-image benchmark extension."""

import argparse
import base64
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
from html import escape
from io import BytesIO
import json
from pathlib import Path
import random
import re
import shutil
import sqlite3

import pandas as pd
from PIL import Image

import GenerateBenchmark as benchmark


BENCHMARK = benchmark.OUTPUT_ROOT
STAGING = BENCHMARK / '.staging' / 'revision'
SHARED_RELEASE = BENCHMARK / 'shared_evaluation'
SHARED = {'uncertain_normal': 0, 'uncertain_typo_corruption': 2}
REPAIRS = {
    'McKinley Park, Chicago': (
        "Which southwest Chicago neighborhood once had a swampy steelworkers' settlement nicknamed Ducktown?",
        ('many steelworkers lived', 'area was swampy', 'was called "Ducktown'), ('Austin, Chicago',),
    ),
    'Acasta Gneiss': (
        'Which ancient Canadian gneiss is displayed in the Peter Russell Rock Garden?',
        ('tonalite gneiss in the Slave craton', 'Peter Russell Rock Garden'), ('Oldest dated rocks',),
    ),
}
SHARED_REPAIRS = {
    'uncertain_normal_0002': (
        'Which summit belongs to both the Ramolkamm group and the broader Otztal Alps?',
        ('Ramolkamm group',), ('Irrsee', 'Siege of Vienna (1485)'),
    ),
    'uncertain_normal_0023': (
        'Which Clyde island became attached to the Renfrewshire bank after silting?',
        ('lying in the estuarine waters of the River Clyde', 'become part of the southern'),
        ('Old Course at St Andrews', 'Alemoor Loch'),
    ),
    'uncertain_normal_0032': (
        'Which Bavarian summit in the Allgau Alps stands at 2,268 metres?',
        ('2,268 metres',), ('Derchinger Baggersee',),
    ),
    'uncertain_normal_0039': (
        'Which Drachten-born cyclist won the junior world scratch title and a national Madison with Niki Terpstra?',
        ('born 23 May 1985 in Drachten', 'Scratch race, UCI Junior World Championships', 'Madison (with Niki Terpstra)'),
        ('Joris Nieuwenhuis', 'Laurens ten Dam'),
    ),
    'uncertain_normal_0044': (
        'Which home automation index groups AllJoyn, Bluetooth LE, and lighting control topics?',
        ('list of home automation topics', 'AllJoyn', 'Bluetooth LE', 'Lighting control system'), ('Major appliance',),
    ),
    'uncertain_normal_0057': (
        'Which Navy vice admiral led the Fourth Fleet before serving as under secretary for defense intelligence?',
        ('Commander, United States Fourth Fleet', 'confirmed by the Senate on November 17, 2017'), ('Sean A. Pybus',),
    ),
    'uncertain_normal_0065': (
        'Which Newark-born Army officer rose to lieutenant general after commanding a division and corps in World War I?',
        ('rank of lieutenant general', 'born in Newark, New Jersey'), ('Gilbert R. Cook',),
    ),
    'uncertain_normal_0070': (
        'Who served as assistant Navy secretary under Lyndon Johnson before leading the GAO response to the savings crisis?',
        ('led the Government Accountability Office', 'Assistant Secretary of the Navy'), ('504th Bombardment Group',),
    ),
    'uncertain_normal_0084': (
        'Which Vermont Infantry captain received an 1890 Medal of Honor for actions at Petersburg in 1865?',
        ('while serving as a Captain', 'issued on July 30, 1890'), ('William Neil Dennison',),
    ),
    'uncertain_normal_0086': (
        "Which university's alumni list includes three university leaders named Chris Garcia, Douglas Girod, and Mondo Kagonyera?",
        ('lists notable alumni', 'Chris Garcia, former president', 'Douglas Girod, current chancellor', 'Mondo Kagonyera'), ('Ty Kelly',),
    ),
    'uncertain_normal_0096': (
        'Which South Indian temple iconography follows Shaiva Agamas and added deity niches under the Cholas?',
        ('governed by the Shaiva Agamas', 'complex was expanding with niches', 'expanded considerably during the Chola period'),
        ('Lingodbhava',),
    ),
    'uncertain_normal_0010': (
        'Which devotional garment arose from a Troyes vision of Christ holding a crucifix-bearing scapular?',
        ('visions of Jesus and Mary appeared', 'In his right Hand He held a scapular'), ('Fivefold Scapular',),
    ),
    'uncertain_normal_0011': (
        'Which Rio Grande historic district includes a 1928 international bridge and river wharfs?',
        ('preserves an intact example', '1928 Roma-Ciudad'), ('Roma, Texas',),
    ),
    'uncertain_normal_0012': (
        'Which English travel series ran into the 1950s and included guides to Wessex and the Dukeries?',
        ('continuing in print until the 1950s', 'The Heart of Wessex', 'The Dukeries'), ('Ernest William Haslehust',),
    ),
    'uncertain_normal_0018': (
        'Which senior FBI official revealed his Watergate role in 2005 after having been pardoned by Reagan?',
        ('pardoned by President Ronald Reagan', '2005, at age 91'), ('Ben Bradlee',),
    ),
    'uncertain_normal_0019': (
        'Which island near Xiamen sheltered HMS Rattler for repairs after it struck a rock in 1853?',
        ('4,400', 'HMS Rattler struck', 'beached at Tae-tan'), ('Furen Temple',),
    ),
    'uncertain_normal_0022': (
        'Which cylindrical London office tower was built from ten-foot precast concrete blocks?',
        ('architecturally notable building off Kingsway', 'a cylindrical tower', 'Each block is of 10 feet'),
        ('George Marsh (architect)',),
    ),
    'uncertain_normal_0028': (
        'Which Toronto neighbourhood redeveloped former industrial land where the lakeside Molson brewery stood until 2006?',
        ('neighbourhood in Toronto', 'former industrial lands', 'lakeside Toronto Molson brewery'), ('Kensington Market',),
    ),
    'uncertain_normal_0029': (
        'Which forty-second Carnatic parent scale has listed compositions by both Balamuralikrishna and Koteeswara Iyer?',
        ('42nd melakarta', 'vamsa by Dr', 'Sadananda by Koteeswara Iyer'), ('Melakarta',),
    ),
    'uncertain_normal_0048': (
        'Which British siege battery formed at Portland from Dorsetshire personnel and was disbanded in 1919?',
        ('formed at Portland', 'battery was disbanded in 1919'), ('East Riding Royal Garrison Artillery',),
    ),
    'uncertain_normal_0049': (
        'Which Vermont state park can be reached from both Burrows and Monroe trailheads?',
        ('largest state park in Vermont', 'most popular access points are the Burrows Trailhead'),
        ('List of mountains of Vermont',),
    ),
    'uncertain_normal_0054': (
        "Which state's history of cannabis regulation starts with a 1917 restriction and later includes Amendment 64?",
        ('first restricted cannabis on March 30, 1917', 'which was passed by voters on November 6, 2012'),
        ('Cannabis on American Indian reservations',),
    ),
    'uncertain_normal_0059': (
        "Which Indiana congressman served on Hammond's city council before sponsoring the 1934 Alien Exclusion Act?",
        ('member of the city council of Hammond', 'In 1934 he sponsored a bill'), ("Indiana's 1st congressional district",),
    ),
    'uncertain_normal_0060': (
        'Which overview compares early Canadian crust, Jack Hills zircon, and an Earth fragment returned by Apollo 14?',
        ('northwestern Canada', 'enclosed in a metamorphosed sandstone conglomerate in the Jack Hills',
         'Apollo 14 astronauts returned several rocks'), ('Acasta Gneiss',),
    ),
    'uncertain_normal_0063': (
        'Which Nobel laureate list counted 17 recipients in 2021, with twelve Peace winners and one in Economics?',
        ('17 were Black recipients', 'twelve in Peace'), ('Tenth East Asia Summit', 'Pete Souza'),
    ),
    'uncertain_normal_0064': (
        'Which glacier south of its namesake village is connected to Batura Glacier?',
        ('situated in the south side', 'linked with Batura Glacier'), ('Ayub National Park', 'Rama Lake (Pakistan)'),
    ),
    'uncertain_normal_0066': (
        'Which previously unnamed Antarctic peak was measured in 2006 and found to overtop Mount Craddock?',
        ('highest point on Craddock Massif', 'being higher than Mt Craddock', 'measured the height of this unnamed peak'),
        ('Mount Epperly',),
    ),
    'uncertain_normal_0067': (
        'Which partial solar eclipse in late 2032 belongs to both semester and Metonic series?',
        ('partial solar eclipse will occur on November 3, 2032', 'member of a semester series', 'metonic series repeats'),
        ('Solar eclipse of July 9, 1945',),
    ),
    'uncertain_normal_0068': (
        'Which honeybee mite lays eggs on airway walls after entering bees less than two weeks old?',
        ('female mite attaches', 'mites parasitize young bees'), ('Russian honey bee',),
    ),
    'uncertain_normal_0074': (
        'Which fiber bundle forms the upper layer of the substantia innominata and carries lentiform fibers toward the thalamus?',
        ('superior layer of the substantia innominata', 'derived from the medullary lamina'), ('Pallidothalamic tracts',),
    ),
    'uncertain_normal_0075': (
        'Which Czech town developed linen and muslin weaving under the Zierotin family and was first recorded in 1267?',
        ('first written mention', 'acquired by the Zierotin family', 'weaving linen and muslin'), ('Vír', 'Sibřina'),
    ),
    'uncertain_normal_0078': (
        'Which provisional Greek state adopted its first constitution at Epidaurus and was reorganized at Troezen in 1827?',
        ('Provisional Administration of Greece', 'first Greek Constitution', 'National Assembly at Troezen'),
        ('Greek War of Independence',),
    ),
    'uncertain_normal_0080': (
        'Which county administered by Baoding covers 311 square kilometres and contains Xiaoli and Pingwang?',
        ('jurisdiction of Baoding', 'area of the county is 311', 'Xiaoli', 'Pingwang'), ('Gaobeidian',),
    ),
    'uncertain_normal_0081': (
        'Which Mount Rainier river meets Clear Fork to form the Cowlitz and reaches Gifford Pinchot National Forest?',
        ('confluence of the Ohanapecosh River and the Clear Fork', 'final reach is in Gifford Pinchot'), ('Capitol Lake',),
    ),
    'uncertain_normal_0082': (
        'Which Portuguese year saw soldier Jose Jorge Loureiro born and botanist Joao de Loureiro die?',
        ('Events in the year', 'José Jorge Loureiro, soldier', 'João de Loureiro, Jesuit missionary'), ('José Jorge Loureiro',),
    ),
    'uncertain_normal_0089': (
        'Which North Western Railway division formed in 1951 contains the Bhagat Ki Kothi locomotive sheds?',
        ('four railway divisions under North Western Railway', 'formed on 5 November 1951', 'Bhagat Ki Kothi railway station'),
        ('Central Railway zone',),
    ),
    'uncertain_normal_0090': (
        'Which Indonesian cabinet included the first female foreign minister and was sworn in by Widodo in 2014?',
        ('sworn in on 27 October 2014', "country's first female foreign minister"), ('Tenth East Asia Summit',),
    ),
    'uncertain_normal_0091': (
        'Which ancient language related to Basque is attested by personal and divine names in Latin funerary texts?',
        ('represent a precursor of the Basque language', 'votive and funerary texts in Latin'), ('Portuguese people',),
    ),
    'uncertain_normal_0092': (
        'Which 1968 presidential contest gave Nixon almost 60 percent of the vote and awarded five electoral votes?',
        ('Voters chose five representatives', '59.82% of the popular vote'),
        ('1968 United States presidential election in New Mexico',),
    ),
    'uncertain_normal_0093': (
        'Which branch of warfare was formerly called combined operations in Britain and saw greater specialization after Gallipoli?',
        ('Since the Gallipoli Campaign', 'British Empire at the time these were called combined operations'), ('June 6, 1944, order of the day',),
    ),
    'uncertain_normal_0094': (
        'Which golf tournament returned in 1994 as a 72-hole event and gave Annika Sorenstam her first professional win?',
        ('resurrected in 1994', 'Annika Sörenstam won that year'), ('Attack on Broome',),
    ),
    'uncertain_normal_0095': (
        'Which Turkish provincial directory groups the villages of Kapakli and Abakolu under different districts?',
        ('list of populated places', 'Kapaklı, Karabük', 'Abakolu, Eflani'), ('Eflani',),
    ),
    'uncertain_normal_0098': (
        'Which Rio team pursuit silver medallist and his sister made the Australian Olympic cycling team in London?',
        ('2012 London Olympics, alongside his sister', 'silver medal in the team pursuit'), ('2016 Continental Cycling Championships',),
    ),
    'uncertain_typo_corruption_0002': (
        'Which Helsinki Olympic delegation sent 87 competitors across 11 sports, including 13 male rowers?',
        ('87 competitors', '13 male rowers'), ('Davor Jelaska',),
    ),
    'uncertain_typo_corruption_0005': (
        "Which 1938 Federal Triangle building had its cornerstone laid with George Washington's silver trowel?",
        ('Completed in 1938', 'eastern point of the Federal Triangle', 'laid the building cornerstone with the silver trowel'),
        ('National Archives Building',),
    ),
    'uncertain_typo_corruption_0006': (
        'Which port city on Osaka Bay was founded in 1889 and lost prominence after the Great Hanshin earthquake?',
        ('north shore of Osaka Bay', 'founding in 1889', 'Great Hanshin earthquake diminished'), ('Suspension bridge',),
    ),
    'uncertain_typo_corruption_0007': (
        'Which peak southeast of Mount Charleston can be reached from both South Loop and Harris Springs trails?',
        ('southeast of Mount Charleston', 'South Loop Trail and the Harris Springs Trail'), ('Echo Canyon State Park',),
    ),
    'uncertain_typo_corruption_0011': (
        'Which British naval support agency merged with the Port Auxiliary Service in 1976 and disbanded in 2008?',
        ('merged with the former Port Auxiliary Service in 1976', 'disbanded on 31 March 2008'), ('TSMV Southsea',),
    ),
    'uncertain_typo_corruption_0012': (
        'Which geographic overview covers Cook Strait, Stewart Island, and the contrast between the Southern Alps and volcanic plateau?',
        ('separated by the Cook Strait', 'third-largest is Stewart Island', 'dominated by the Southern Alps'), ('Volcanism of New Zealand',),
    ),
    'uncertain_typo_corruption_0014': (
        'Which observatory west of Kazan has a North Caucasus station credited with six minor-planet discoveries in 2008?',
        ('20 kilometers west of Kazan', 'North Caucasus region', 'discovery of 6 minor planets in 2008'), ('Arsenyevka', 'Kamchatka (river)'),
    ),
    'uncertain_typo_corruption_0016': (
        'Which Ontario provincial park southwest of Coboconk has 506 campsites by the Trent-Severn Waterway?',
        ('along the Trent-Severn Waterway', '506 campsites'), ('Glanmore National Historic Site', 'Fallowfield station (Ontario)'),
    ),
    'uncertain_typo_corruption_0019': (
        'Which basal ganglia pathways combine fibers traveling through and around the internal capsule before reaching the thalamus?',
        ('part of the basal ganglia', 'sweep around the posterior limb', 'through the posterior limb', 'travel to the thalamus'), ('Ansa lenticularis',),
    ),
    'uncertain_typo_corruption_0021': (
        'Which Sufi shrine type takes its name from the Persian word for threshold and often houses pilgrims?',
        ('often associated with Sufi eating and meeting rooms', 'derived from a Persian word'), ('Alevism',),
    ),
    'uncertain_typo_corruption_0022': (
        'Which Barcelona Olympic event had 41 athletes and required clearing 1.92 metres to qualify?',
        ('High Jump event at the 1992 Summer Olympics in Barcelona', '41 participating athletes', 'qualification mark'),
        ('Athletics at the 2012 Summer Olympics – Men\'s 110 metres hurdles',),
    ),
    'uncertain_typo_corruption_0023': (
        'Which 1942 air raid struck an Australian pearling port used by evacuees fleeing Java?',
        ('attacked by Japanese fighter planes on 3 March 1942', 'small pearling port', 'following the Japanese invasion of Java'),
        ("Women's Australian Open",),
    ),
    'uncertain_typo_corruption_0013': (
        'Which 1968 presidential contest gave Nixon a twelve-point win after Agnew campaigned in his place?',
        ('Spiro Agnew did all the campaigning', '12-point margin against Humphrey'),
        ('1968 United States presidential election in Nebraska',),
    ),
    'uncertain_typo_corruption_0017': (
        'Which New Zealand birthday honours list includes surgeon Alexander Gillies and museum director Robert Falla?',
        ('announced on 13 June 1959', 'Alexander Gillies', 'Falla – director of the Dominion Museum'), ('Alexander Gillies',),
    ),
    'uncertain_typo_corruption_0018': (
        "Which Cambodian lake south of Phnom Penh is a fishing destination beside a temple from Jayavarman VII's reign?",
        ('south of Phnom Penh', 'popular fishing spot', 'during the reign of Jayavarman VII'), ('Phnom Chisor',),
    ),
    'uncertain_typo_corruption_0020': (
        'Which Argentine state freight operator managed a 10,841-kilometre metre-gauge network assembled from two earlier railways?',
        ('Argentine State-owned company', 'built by Central Northern and Province of Santa Fe Railways'), ('Salta–Antofagasta railway',),
    ),
    'uncertain_typo_corruption_0025': (
        "Which Georgetown, Texas, park has a lagoon beside the San Gabriel's South Fork?",
        ('lagoon and park along the South Fork',), ('Roma Historic District',),
    ),
    'uncertain_typo_corruption_0029': (
        'Which Yana Plateau lake drains into a tributary of the Derbeke called the Seen?',
        ('largest lake of the Yana Plateau', 'tributary of the Derbeke, is the outflow'), ('Derbeke River',),
    ),
    'uncertain_typo_corruption_0032': (
        'Which Catholic devotional bundle grew from four scapulars to five when the red one was added in 1847?',
        ('originally was a four-fold scapular', 'In 1847, the Red Passionist Scapular was added'), ('Red Scapular of the Passion',),
    ),
    'uncertain_typo_corruption_0035': (
        'Which graphic novel by a Naughty Dog writer sends its protagonist back in time to save his wife?',
        ('fantasy graphic novel written by Neil Druckmann', 'go back in time and save his dying wife', 'working at the video game developer Naughty Dog'),
        ('Neil Druckmann',),
    ),
    'uncertain_typo_corruption_0036': (
        'Which National Register thematic group catalogs Pueblo Revival buildings from a 1920s Miami Springs development?',
        ('added to the National Register of Historic Places',), ('Hequembourg House',),
    ),
    'uncertain_typo_corruption_0034': (
        "Which Southampton suburb lost over 350 residents aboard Titanic and now houses St Mary's Stadium?",
        ('home to Southampton F.C.', 'residents died aboard RMS Titanic'), ('Bitterne Manor',),
    ),
    'uncertain_typo_corruption_0037': (
        'Which Latter-day Saint community formed its first branch in 1840 and reported only one congregation in 2019?',
        ('reported 290 members in one congregation', 'first Manx branch to be formed'), ("Utah Territory's at-large congressional district",),
    ),
    'uncertain_typo_corruption_0039': (
        'Which Pennsylvania historic register list contains 54 entries and only one National Historic Landmark?',
        ('complete list of the properties and districts', '54\u00a0properties and districts', 'further designated as a National Historic Landmark'),
        ('Valentine Weaver House',),
    ),
    'uncertain_typo_corruption_0042': (
        'Which total eclipse in Saros 145 crossed Greenland and Scandinavia during the final year of World War II?',
        ('total solar eclipse occurred on July 9, 1945', 'across Greenland and into Scandinavia', 'part of Saros cycle 145'),
        ('Solar eclipse of November 3, 2032',),
    ),
    'uncertain_typo_corruption_0047': (
        'Which Italian Jurassic formation contains Cenoceras fossils as well as remains of dinosaurs?',
        ('geological formation in Italy', 'presence of marine fauna such as the nautiloid Cenoceras', 'The Dinosaur Fossils found'),
        ('Battle of the Silarus', 'Lago Bianco'),
    ),
    'uncertain_typo_corruption_0053': (
        'Which 1555 engagement on a sacred island led to purification rites and advanced Mori control of western Japan?',
        ('only battle to be fought on the sacred island', 'Extensive purification rituals', 'foremost position in western Japan'), ('Kobe',),
    ),
    'uncertain_typo_corruption_0054': (
        'Which San Francisco reservoir had a world-record earth-fill dam in 1925 and replaced it for seismic safety?',
        ('largest earth-fill dam in the world', 'city and county of San Francisco owns', 'Due to concerns about its seismic rating'),
        ('Lake McClure', 'Candlewood Lake'),
    ),
    'uncertain_typo_corruption_0055': (
        'Which evolutionary history connects Cambrian jawless vertebrates to the Devonian ancestors of four-limbed animals?',
        ('began about 530 million years ago', 'first fish lineages belong', 'lobe-finned fish that the tetrapods evolved'), ('Sea urchin',),
    ),
    'uncertain_typo_corruption_0056': (
        'Which Vellore seminary was founded in 1857 and gives its graduates the name Baqavi?',
        ('college in Vellore', 'established in 1857', 'graduates of this Madarasa'), ('Shah Abdul Wahhab',),
    ),
    'uncertain_typo_corruption_0057': (
        'Which Virginia county register snapshot records 19 historic places and districts, including just one national landmark?',
        ('complete list of the properties and districts', '19 properties and districts listed'), ('John W. Miller House',),
    ),
    'uncertain_typo_corruption_0059': (
        'Which northwestern Tasmanian river flows for 61 kilometres through rainforest before joining the Arthur River?',
        ('perennial river located in north western Tasmania', 'flows for 61 kilometres', 'cool temperate rainforest'), ('Billy Goat Reefs',),
    ),
    'uncertain_typo_corruption_0040': (
        'Which gate in Rome houses the Garibaldi Museum and once carried the old Aurelia road?',
        ('gate houses the National Association of Garibaldi', 'Via Aurelia vetus passed through it'), ('Tabularium',),
    ),
    'uncertain_typo_corruption_0049': (
        'Which Boston murder case involved a child found on Deer Island and identified in September 2015?',
        ('shoreline of Deer Island near Boston', 'identified on September 18, 2015', 'convicted of murder in the second degree'),
        ('United States regulation of point source water pollution',),
    ),
    'uncertain_typo_corruption_0071': (
        "Which Irish leadership contest followed Eamon Gilmore's resignation and gave Joan Burton 78 percent?",
        ('resignation of Tánaiste Eamon Gilmore', 'Joan Burton was elected as leader with 78%'), ('2009 Dublin South by-election',),
    ),
    'uncertain_typo_corruption_0077': (
        "Which Britney Spears single reunited her with Max Martin and got a radio edit over its title's pronunciation?",
        ('comeback song to Martin since 2001', 'sounds like', 'An edited version of the song'), ('B in the Mix: The Remixes Vol. 2',),
    ),
    'uncertain_typo_corruption_0089': (
        "Which annual maritime-loss list covers the year of King George V's Silver Jubilee?",
        ('ships sunk, foundered, grounded, or otherwise lost',), ('List of shipwrecks in 1929',),
    ),
    'uncertain_typo_corruption_0092': (
        'Which Rochester graduate commanded Naval Special Warfare before serving as deputy commander of USSOCOM from 2014 to 2016?',
        ('graduated from University of Rochester', 'Naval Special Warfare Command from 2011 to 2013', 'from 2014 to 2016'), ('Joseph D. Kernan',),
    ),
    'uncertain_typo_corruption_0065': (
        "Which fossil-specimen overview connects Cope's porous vertebrae with a Wyoming skeleton once called Dynamosaurus?",
        ('partial vertebrae', 'giant porous vertebra', 'found in Wyoming in 1900'), ('Evolution of fish',),
    ),
    'uncertain_typo_corruption_0069': (
        'Which archipelago of 36 islands remained under Taiwanese administration after its mainland county was partitioned in 1949?',
        ('archipelago of 36 islands', 'partition in 1949'), ('Dadan Island',),
    ),
    'uncertain_typo_corruption_0073': (
        'Which ACC football program claims nine national titles and shares a home stadium with the Steelers?',
        ('Atlantic Coast Conference', 'claims nine national championships', 'share with the National Football League'), ('American football',),
    ),
    'uncertain_typo_corruption_0079': (
        'Which medieval island occupation began in 1248 and lasted until about 1250 with support from Achaea?',
        ('period between 1248 and late 1249', 'aid from the Principality of Achaea'), ('Mascames',),
    ),
    'uncertain_typo_corruption_0080': (
        'Which sport developed a four-down rule after its first college match between Rutgers and Princeton?',
        ('ten yards in four downs', 'between two college teams, Rutgers and Princeton'), ('Canadian football',),
    ),
    'uncertain_typo_corruption_0082': (
        "Which colonial-era Shinto shrine once occupied the site of Taipei's Grand Hotel?",
        ('highest ranking Japanese Shinto shrine', 'now Zhongshan District, Taipei', "Grand Hotel stands at the shrine's former site"), ('Taiwanese yen',),
    ),
    'uncertain_typo_corruption_0085': (
        'Which regional summit brought 18 delegations to Kuala Lumpur in November 2015?',
        ('Kuala Lumpur, Malaysia on November', 'heads of government of the eighteen countries'), ('Working Cabinet (2014–2019)',),
    ),
    'uncertain_typo_corruption_0099': (
        "Which 26-storey Portland condominium tower was built on an early timber baron's former homesite?",
        ('residential high-rise building located in downtown Portland', 'site of his original residence', 'has 26 floors'), ('Campbell Hotel',),
    ),
}
ADDITIONAL_EVIDENCE = {
    'uncertain_typo_corruption_0036': (
        'The National Park Service nomination describes Pueblo Revival buildings from a suburban Miami development built between 1924 and 1927.',
        'https://npgallery.nps.gov/NRHP/GetAsset/NRHP/64000114_text#page=2',
    ),
    'uncertain_typo_corruption_0089': (
        'King George V celebrated his Silver Jubilee in 1935.', 'https://www.royal.uk/george-v',
    ),
}
PARQUET_JSON_FIELDS = ('typo_edits', 'query_quality', 'local_retrieval_screen')


def load_json(path):
    return json.loads(path.read_bytes())


def normalized(query):
    return ' '.join(benchmark.TOKEN_RE.findall(query)).casefold()


def lookup_index(articles):
    index = sqlite3.connect(':memory:')
    index.execute('CREATE VIRTUAL TABLE articles USING fts5(article_id UNINDEXED, title, content)')
    index.executemany('INSERT INTO articles VALUES (?,?,?)', (
        (row.article_id, row.title, row.text) for row in articles.itertuples(index=False)
    ))
    return index


def shortlist(index, query, target):
    tokens = dict.fromkeys(t.casefold() for t in benchmark.TOKEN_RE.findall(query)
                           if len(t) > 2 and t.casefold() not in benchmark.STOPWORDS)
    expression = ' OR '.join(f'"{token}"' for token in tokens)
    results = index.execute(
        'SELECT article_id, title, bm25(articles) FROM articles WHERE articles MATCH ? '
        'ORDER BY bm25(articles) LIMIT 10', (expression,),
    ).fetchall() if expression else []
    return {
        'target_rank_in_top_10': next((i for i, item in enumerate(results, 1) if item[0] == target), None),
        'candidate_articles': [{'article_id': aid, 'title': title, 'bm25': score} for aid, title, score in results],
        'human_review_required': True,
        'scope': 'Local full-text shortlist. Semantic uniqueness requires review.',
    }


def repair_clue(record, article, slot, index, repair):
    query, markers, alternatives = repair
    sentences = [x.strip() for x in re.split(r'(?<!\bMt\.)(?<=[.!?])\s+|\n+', article['text']) if x.strip()]
    selected = []
    for marker in markers:
        position = next(i for i, text in enumerate(sentences, 1) if marker.casefold() in text.casefold())
        selected.append({'sentence_id': f'S{position:02d}', 'text': sentences[position - 1]})
    evidence = {'supporting_sentence_ids': [s['sentence_id'] for s in selected],
                'supporting_sentences': selected, 'image_observation': ''}
    reference = benchmark.clean_english(' '.join(s['text'] for s in selected))
    if record['record_id'] in ADDITIONAL_EVIDENCE:
        fact, url = ADDITIONAL_EVIDENCE[record['record_id']]
        reference += ' ' + fact
        evidence['external_source_urls'] = [url]
    edited = query
    count = record['number_of_typos']
    if count:
        edited, record['typo_edits'] = benchmark.typo_variant(query, count, random.Random(slot['typo_seed']))
        assert edited != query
    quality = benchmark.query_quality(query, article, evidence['supporting_sentence_ids'], [
        {'sentence_id': s['sentence_id'], 'source_text': s['text']} for s in selected
    ], record['condition'])
    record.update(query=edited, original_query=query, reference=reference, evidence=evidence,
                  query_quality={'status': 'review_required' if quality else 'passed', 'issues': quality,
                                 'human_review_required': True},
                  local_retrieval_screen=shortlist(index, query, record['answer']['article_id']))
    record['semantic_uniqueness_review'] = 'reported_alternatives_checked'
    record['local_retrieval_screen']['reported_alternatives_reviewed'] = list(alternatives)
    return record


def parquet_updates(frame, records):
    for record in records:
        mask = frame['record_id'] == record['record_id']
        assert mask.sum() == 1
        for field in ('query', 'original_query', 'reference', 'semantic_uniqueness_review'):
            frame.loc[mask, field] = record[field]
        for field in PARQUET_JSON_FIELDS:
            frame.loc[mask, field] = json.dumps(record.get(field, []), ensure_ascii=False)
        for field in ('supporting_sentence_ids', 'supporting_sentences'):
            frame.loc[mask, field] = json.dumps(record['evidence'].get(field, []), ensure_ascii=False)
    return frame


def stage_repairs(articles_by_id, index):
    prior = load_json(BENCHMARK / '.staging' / 'selection_manifest.json')
    slots = {row['record_id']: row for row in prior['query_slots']}
    repaired = defaultdict(list)
    all_paths = list((BENCHMARK / 'json').glob('*/*.json'))
    seen = set()
    for path in all_paths:
        row = load_json(path)
        if row.get('query') and row['answer']['title'] not in REPAIRS:
            seen.update(normalized(row[key]) for key in ('query', 'original_query'))
    for path in all_paths:
        row = load_json(path)
        if row['answer']['title'] not in REPAIRS:
            continue
        replacement = repair_clue(row, articles_by_id[row['answer']['article_id']], slots[row['record_id']], index,
                                  REPAIRS[row['answer']['title']])
        keys = {normalized(replacement[key]) for key in ('query', 'original_query')}
        assert not keys & seen
        seen.update(keys)
        condition = row['condition']
        benchmark.write_json(STAGING / 'repairs' / condition / path.name, replacement)
        repaired[condition].append(replacement)
        print(f'{row["record_id"]}: {replacement["original_query"]}', flush=True)
    assert sum(map(len, repaired.values())) == len(REPAIRS)
    return repaired


def publish_repairs(repaired, evaluation):
    folders = {'text_normal': 'Normal', 'text_typo': 'Typo'}
    for condition, records in repaired.items():
        local_parquet = BENCHMARK/'parquet'/f'{condition}.parquet'
        drive_condition = evaluation/'text'/folders[condition]
        drive_parquet = drive_condition/'parquet'/local_parquet.name
        local_table = parquet_updates(pd.read_parquet(local_parquet), records)
        drive_table = parquet_updates(pd.read_parquet(drive_parquet), records)
        for staged in (STAGING/'repairs'/condition).glob('*.json'):
            record = load_json(staged)
            for dest in (BENCHMARK/'json'/condition/staged.name, drive_condition/'json'/staged.name):
                previous = load_json(dest)
                assert previous['record_id'] == record['record_id'] and previous['answer'] == record['answer']
                benchmark.write_json(dest, record)
                assert load_json(dest) == record
        write_parquet(local_parquet, local_table)
        write_parquet(drive_parquet, drive_table)
        print(f'{condition}: verified revised JSON and Parquet locally and on the mounted Drive', flush=True)
    update_repaired_preview(BENCHMARK/'Preview.html', repaired['text_typo'][0])
    update_repaired_preview(evaluation/'explanation'/'Preview.html', repaired['text_typo'][0])


def update_repaired_preview(path, record):
    if not path.is_file():
        return
    original = path.read_text(encoding='utf-8')
    text = original.replace('Which rock in Caonada si the oldets known exposed rokc in the world?',
                            escape(record['query'])).replace(
        'Which rock in Canada is the oldest known exposed rock in the world?', escape(record['original_query']))
    text = re.sub(r'(<code>text_typo</code>.*?<summary>Supporting reference</summary><p>).*?(</p></details>)',
                  lambda match: match[1] + escape(record['reference']) + match[2], text, count=1, flags=re.S)
    if text != original:
        write_text(path, text)


def write_text(path, text):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_bytes(text.encode('utf-8'))
    temp.replace(path)


def write_parquet(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.parquet.tmp')
    frame.to_parquet(temp, index=False)
    temp.replace(path)
    assert pd.read_parquet(path).equals(frame)


def shared_assignments(links, previous_targets):
    rng = random.Random(benchmark.SEED)
    entries = defaultdict(dict)
    for row in links.itertuples(index=False):
        entries[row.image_id].setdefault(row.article_id, row._asdict())
    entries = {iid: rows for iid, rows in entries.items() if len(rows) > 1}
    candidates = {iid: sorted(rows.keys() - previous_targets) for iid, rows in entries.items()}
    images = sorted(iid for iid, targets in candidates.items() if targets)
    rng.shuffle(images)
    for targets in candidates.values():
        rng.shuffle(targets)
    by_article = {}

    def assign(slot, visited):
        for aid in candidates[slot[0]]:
            if aid in visited:
                continue
            visited.add(aid)
            if aid not in by_article or assign(by_article[aid], visited):
                by_article[aid] = slot
                return True
        return False

    for iid in images:
        assign((iid, 0), set())
    unique_count = len(by_article)
    for iid in images:
        if len(by_article) == 200:
            break
        assign((iid, 1), set())
    if len(by_article) != 200:
        raise RuntimeError(f'Only {len(by_article)} unused article targets could be assigned.')
    assignments = defaultdict(list)
    for aid, (iid, _) in by_article.items():
        assignments[iid].append(aid)
    assert len(assignments) == unique_count
    result = {name: [] for name in SHARED}
    singles = []
    for iid, targets in assignments.items():
        if len(targets) == 2:
            rng.shuffle(targets)
            for name, aid in zip(SHARED, targets):
                result[name].append((iid, aid))
        else:
            singles.append((iid, targets[0]))
    rng.shuffle(singles)
    for name, selected in result.items():
        shortfall = 100 - len(selected)
        selected.extend(singles[:shortfall])
        del singles[:shortfall]
        rng.shuffle(selected)
    manifest = []
    for condition, selected in result.items():
        for i, (iid, aid) in enumerate(selected, 1):
            rid = f'{condition}_{i:04d}'
            manifest.append(dict(entries[iid][aid], condition=condition, record_id=rid, index=i,
                                 number_of_typos=SHARED[condition], typo_seed=benchmark.stable_seed(rid + '_typo'),
                                 image_candidate_article_ids=sorted(entries[iid]),
                                 reused_across_new_conditions=len(assignments[iid]) == 2))
    return manifest


def build_image(slot):
    source = benchmark.SOURCE_ROOT / slot['relative_path']
    fmt, _ = benchmark.source_image_extension(source)
    count = SHARED[slot['condition']]
    transformations = []
    if count:
        rng = random.Random(benchmark.stable_seed(slot['record_id'] + '_transform'))
        techniques = rng.sample(benchmark.TECHNIQUES, count)
        buffer = BytesIO()
        with Image.open(source) as image:
            transformed, transformations = benchmark.apply_transformations(image, techniques, rng)
            transformed.save(buffer, 'JPEG', quality=93, optimize=True)
        raw = buffer.getvalue()
    else:
        raw = source.read_bytes()
    corruption = benchmark.corruption_fields(transformations)
    label = f"_02typos_02techniques_{slot['index']:04d}" if count else f"_{slot['index']:04d}"
    filename = slot['condition'] + label
    if corruption:
        filename += '__' + '__'.join(corruption.values())
    filename += '.json'
    image_path = f"hybrid/{slot['condition']}/json/{filename}"
    original_path = '../n10000_train_seed42/' + slot['relative_path'] if count else image_path
    return {
        'image': {'image_id': slot['image_id'], 'source_relative_path': slot['relative_path'],
                  'section_index': slot['section_index'], 'source_format': fmt,
                  'linked_article_count': len(slot['image_candidate_article_ids']),
                  'image_path': image_path, 'image_path_relative': image_path,
                  'original_image_path': original_path, 'original_image_path_relative': original_path},
        'number_of_image_techniques': count, 'applied_transformations': transformations,
        'encoding': 'base64', 'format': 'JPEG' if count else fmt,
        'data': base64.b64encode(raw).decode('ascii'),
        'sha256': hashlib.sha256(raw).hexdigest(), **corruption,
    }


def generation_prompt(batch, articles, feedback):
    blocks = [benchmark.generation_prompt(batch, articles, {})]
    blocks.append('The evaluation image is shared. Ask for the exact target entity, using two specific facts that jointly distinguish it from the other articles. Ask for a district when the target is a district, a person when it is a person, and an overview or collection when it is a list or annual article. Do not ask for an attribute, date, statistic, or containing place as the answer. Avoid generic definitions, namesake clues that give away the title, and names copied from the answer. Do not mention the image, the source, or other candidates in the question.')
    for slot in batch:
        others = [articles[aid]['title'] for aid in slot['image_candidate_article_ids'] if aid != slot['article_id']]
        blocks.append(f'{slot["record_id"]} other articles sharing the image: {"; ".join(others)}')
        if slot['record_id'] in feedback:
            blocks.append(f'Rewrite {slot["record_id"]} with different facts. Previous draft feedback: {feedback[slot["record_id"]]}')
    return '\n\n'.join(blocks)


def relevant_passages(text, query):
    words = set(normalized(query).split()) - benchmark.STOPWORDS
    passages = [p.strip() for p in benchmark.SENTENCE_RE.split(text) if p.strip()]
    passages.sort(key=lambda p: len(words & set(normalized(p).split())), reverse=True)
    excerpt = ' '.join(p[:160] for p in passages[:2])
    return len(words & set(normalized(excerpt).split())), excerpt


def review_clues(records, slots, articles):
    descriptions = ['Review the clean Wikipedia clues. Say supported=true only if both cited facts are accurate and the expected answer matches the intended title. Reject a question asking for a city when the title is a district, a date when the title is a cabinet, or a category when the title is a list. A list or annual overview needs clues about its specific coverage. Say ambiguous=true if a competing document independently identifies the same answer using the distinctive facts, even if its title differs, or if another entity fits. Use at most 14 words for the reason.']
    for record in records:
        rid = record['record_id']
        slot = slots[rid]
        target = slot['article_id']
        linked = [aid for aid in slot['image_candidate_article_ids'] if aid != target]
        shortlist_ids = [r['article_id'] for r in record['local_retrieval_screen']['candidate_articles'][:3] if r['article_id'] != target]
        others = list(dict.fromkeys(linked + shortlist_ids))
        query = record['original_query']
        ranked = sorted(((*relevant_passages(articles[aid]['text'], query), aid) for aid in others),
                        key=lambda candidate: (-candidate[0], candidate[2]))[:6]
        excerpts = [f"{articles[aid]['title']}: {excerpt}" for _, excerpt, aid in ranked]
        record['local_retrieval_screen']['competing_articles_reviewed'] = [articles[aid]['title'] for _, _, aid in ranked]
        descriptions.append(f"Record {rid}\nClue: {query}\nIntended title: {record['answer']['title']}\nEvidence: {record['reference'][:480]}\nCompetitors: " + '\n'.join(excerpts))
    ids = [r['record_id'] for r in records]
    item = {'type': 'object', 'properties': {
        'record_id': {'type': 'string', 'enum': ids}, 'supported': {'type': 'boolean'},
        'ambiguous': {'type': 'boolean'}, 'reason': {'type': 'string', 'maxLength': 180},
    }, 'required': ['record_id', 'supported', 'ambiguous', 'reason'], 'additionalProperties': False}
    schema = {'type': 'object', 'properties': {'records': {
        'type': 'array', 'minItems': len(ids), 'maxItems': len(ids), 'items': item,
    }}, 'required': ['records'], 'additionalProperties': False}
    review = benchmark.ollama_json(benchmark.TEXT_MODEL, '\n\n'.join(descriptions), schema, num_predict=420)
    return {entry['record_id']: entry for entry in review['records']}


def model_call(callback):
    for attempt in range(3):
        try:
            return callback()
        except Exception as error:
            print(f'Model request retry {attempt + 1}: {error}', flush=True)
            if attempt == 2:
                raise


def attach_shared_clues(record, slot, articles):
    record['image_candidate_articles'] = [
        {'article_id': aid, 'title': articles[aid]['title']} for aid in slot['image_candidate_article_ids']
    ]
    record['image_reused_across_conditions'] = slot['reused_across_new_conditions']
    record['disambiguation_source'] = 'text_query'


def manual_shared_clue(slot, articles, index):
    article = articles[slot['article_id']]
    record = {'record_id': slot['record_id'], 'condition': slot['condition'], 'seed': benchmark.SEED,
              'query_type': 'text_and_image', 'number_of_typos': slot['number_of_typos'],
              'answer': {'article_id': slot['article_id'], 'title': article['title'], 'article_url': article['article_url']}}
    attach_shared_clues(record, slot, articles)
    record = repair_clue(record, article, slot, index, SHARED_REPAIRS[slot['record_id']])
    if record['query_quality']['issues']:
        raise RuntimeError(f"Manual clue {slot['record_id']} failed checks: {record['query_quality']['issues']}")
    return record


def generate_shared(manifest, articles, index):
    query_cache = STAGING/'shared_queries'
    seen = set()
    for path in (BENCHMARK/'json').glob('*/*.json'):
        old = load_json(path)
        if old.get('query'):
            seen.update(normalized(old[field]) for field in ('query', 'original_query'))
    records = {}
    pending = []
    slots = {slot['record_id']: slot for slot in manifest}
    for slot in manifest:
        path = query_cache/f"{slot['record_id']}.json"
        slot['article_title'] = articles[slot['article_id']]['title']
        slot['article_url'] = articles[slot['article_id']]['article_url']
        if not path.is_file() and slot['record_id'] in SHARED_REPAIRS:
            record = manual_shared_clue(slot, articles, index)
            benchmark.write_json(path, record)
        if path.is_file():
            record = load_json(path)
            assert record['answer']['article_id'] == slot['article_id']
            keys = {normalized(record[k]) for k in ('query', 'original_query')}
            assert not seen & keys
            seen.update(keys)
            records[slot['record_id']] = record
        else:
            slot['sentence_cards'] = benchmark.article_sentences(articles[slot['article_id']])
            pending.append(slot)
    feedback_path = STAGING/'shared_query_feedback.json'
    feedback = load_json(feedback_path) if feedback_path.is_file() else {}
    soft_issues = {'query has weak lexical grounding in cited text'}
    print(f'Resuming shared-image queries at {len(records)}/200', flush=True)
    for round_number in range(4):
        if not pending:
            break
        next_round = []
        for start in range(0, len(pending), 3):
            batch = pending[start:start + 3]
            prompt = generation_prompt(batch, articles, feedback)
            schema = benchmark.query_response_schema(batch)
            response = model_call(lambda: benchmark.ollama_json(benchmark.TEXT_MODEL, prompt, schema, num_predict=512))
            candidates = {item['record_id']: item for item in response['records']}
            draft = []
            batch_keys = set()
            for slot in batch:
                rid = slot['record_id']
                candidate = candidates.get(rid, {})
                record = benchmark.create_query_json(slot, candidate, articles, {}, {})
                record['query_type'] = 'text_and_image'
                issues = [i for i in record['query_quality']['issues'] if i not in soft_issues]
                keys = {normalized(record[k]) for k in ('query', 'original_query')}
                if keys & (seen | batch_keys) or (slot['number_of_typos'] and len(keys) != 2):
                    issues.append('The question duplicates a question or typo pattern.')
                if issues:
                    feedback[rid] = f"{record['original_query']} {' '.join(issues)}"
                    next_round.append(slot)
                    continue
                batch_keys.update(keys)
                record['local_retrieval_screen'] = shortlist(index, record['original_query'], slot['article_id'])
                draft.append(record)
            for start_review in range(0, len(draft), 3):
                current = draft[start_review:start_review + 3]
                assessments = model_call(lambda: review_clues(current, slots, articles))
                for record in current:
                    rid = record['record_id']
                    verdict = assessments.get(rid, {})
                    if verdict.get('supported') is not True or verdict.get('ambiguous') is not False:
                        feedback[rid] = f"{record['original_query']} {verdict.get('reason', 'The reviewer did not confirm the intended answer.') }"
                        next_round.append(slots[rid])
                        continue
                    record['local_retrieval_screen']['automated_competitor_review'] = verdict
                    record['semantic_uniqueness_review'] = 'automated_competitor_screen_passed'
                    attach_shared_clues(record, slots[rid], articles)
                    records[rid] = record
                    seen.update(normalized(record[k]) for k in ('query', 'original_query'))
                    benchmark.write_json(query_cache/f'{rid}.json', record)
            benchmark.write_json(feedback_path, feedback)
            print(f'Shared-image queries: {len(records)}/200 (pass {round_number + 1})', flush=True)
        pending = next_round
    if pending:
        raise RuntimeError(f'{len(pending)} questions still need verified repairs. See {feedback_path}.')
    assert len(records) == 200
    return records


def prepare_images(manifest):
    cache = STAGING/'shared_images'

    def prepare(slot):
        path = cache/f"{slot['record_id']}.json"
        if not path.is_file():
            benchmark.write_json(path, build_image(slot))
        return path.stat().st_size

    with ThreadPoolExecutor(max_workers=4) as executor:
        total = sum(executor.map(prepare, manifest))
    print(f'Prepared {len(manifest)} shared-image inputs ({total:,} bytes in JSON)', flush=True)


def export_shared(manifest, evaluation, articles, index):
    hybrid = evaluation/'hybrid'
    if any((hybrid/name/'parquet'/f'{name}.parquet').is_file()
           for name in ('uncertain_both_normal', 'uncertain_both_typo_corruption')):
        raise RuntimeError('This evaluation already uses the four-condition split. Run GenerateJointBenchmark.py to update it.')
    cache = STAGING/'shared_queries'
    images = STAGING/'shared_images'
    releases = defaultdict(list)
    queries = set()
    original_targets = set()
    original_images = set()
    for path in (BENCHMARK/'json').glob('*/*.json'):
        previous = load_json(path)
        original_targets.add(previous['answer']['article_id'])
        if previous.get('image'):
            original_images.add(previous['image']['image_id'])
        if previous.get('query'):
            queries.update(normalized(previous[key]) for key in ('query', 'original_query'))
    links = pd.read_parquet(benchmark.DATASET_ROOT/'usable_article_images.parquet')
    linked_articles = links.groupby('image_id')['article_id'].apply(set).to_dict()
    targets = {slot['article_id'] for slot in manifest}
    assert len(targets) == 200 and not (targets & original_targets)
    for slot in manifest:
        rid = slot['record_id']
        if rid in SHARED_REPAIRS:
            record = manual_shared_clue(slot, articles, index)
        else:
            record = load_json(cache/f'{rid}.json')
        image_record = load_json(images/f'{rid}.json')
        record.update(image_record)
        candidates = {article['article_id'] for article in record['image_candidate_articles']}
        assert candidates == linked_articles[slot['image_id']] and len(candidates) > 1
        assert slot['image_id'] not in original_images
        assert record['answer']['article_id'] == slot['article_id'] and slot['article_id'] in candidates
        assert record['image']['image_id'] == slot['image_id']
        verdict = record['local_retrieval_screen'].get('automated_competitor_review')
        if verdict:
            assert verdict['supported'] and not verdict['ambiguous']
        else:
            assert rid in SHARED_REPAIRS and record['semantic_uniqueness_review'] == 'reported_alternatives_checked'
        keys = {normalized(record[k]) for k in ('query', 'original_query')}
        assert not queries & keys
        queries.update(keys)
        raw = base64.b64decode(record['data'], validate=True)
        assert hashlib.sha256(raw).hexdigest() == record['sha256']
        with Image.open(BytesIO(raw)) as image:
            image.load()
        count = SHARED[slot['condition']]
        assert record['number_of_typos'] == record['number_of_image_techniques'] == count
        if count:
            variant, edits = benchmark.typo_variant(record['original_query'], count, random.Random(slot['typo_seed']))
            assert variant == record['query'] and edits == record['typo_edits']
            assert len({item['name'] for item in record['applied_transformations']}) == count
        elif record['query'] != record['original_query'] or record['applied_transformations']:
            raise RuntimeError(f'Unexpected changes in {rid}')
        relative = record['image']['image_path']
        destination = SHARED_RELEASE/relative
        if not destination.is_file() or load_json(destination) != record:
            benchmark.write_json(destination, record)
        assert load_json(destination) == record
        row = benchmark.parquet_row(record)
        row.update(linked_article_count=len(candidates),
                   image_candidate_articles=json.dumps(record['image_candidate_articles'], ensure_ascii=False),
                   image_reused_across_conditions=record['image_reused_across_conditions'],
                   disambiguation_source=record['disambiguation_source'],
                   external_source_urls=json.dumps(record['evidence'].get('external_source_urls', [])))
        releases[slot['condition']].append(row)
    package_files = []
    for condition, rows in releases.items():
        assert len(rows) == 100 and len({row['source_image_id'] for row in rows}) == 100
        directory = SHARED_RELEASE/'hybrid'/condition
        assert {SHARED_RELEASE/row['image_path'] for row in rows} == set((directory/'json').glob('*.json'))
        for row in rows:
            if row['number_of_image_techniques']:
                assert (evaluation/row['original_image_path']).is_file()
        relative = Path('hybrid')/condition/'parquet'/f'{condition}.parquet'
        frame = pd.DataFrame(rows)
        write_parquet(SHARED_RELEASE/relative, frame)
        package_files.extend(Path(row['image_path']) for row in rows)
        package_files.append(relative)

    remaining = sum((SHARED_RELEASE/path).stat().st_size for path in package_files if not (evaluation/path).exists())
    if remaining > shutil.disk_usage(evaluation).free:
        raise RuntimeError(f'The mounted Drive needs {remaining:,} free bytes to finish publishing.')
    for relative in package_files:
        src, dest = SHARED_RELEASE/relative, evaluation/relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.is_file():
            temp = dest.with_suffix(dest.suffix + '.uploading')
            shutil.copyfile(src, temp)
            temp.rename(dest)
        assert src.read_bytes() == dest.read_bytes(), relative

    for condition, rows in releases.items():
        directory = evaluation/'hybrid'/condition
        assert {evaluation/row['image_path'] for row in rows} == set((directory/'json').glob('*.json'))
        assert all((evaluation/row['original_image_path']).is_file() for row in rows)
        print(f'{condition}: verified all 100 JSONs and the Parquet on G:', flush=True)
    update_guides(evaluation, manifest)


def thumbnail(record):
    with Image.open(BytesIO(base64.b64decode(record['data'], validate=True))) as image:
        thumb = image.convert('RGB')
        thumb.thumbnail((900, 600))
        buffer = BytesIO()
        thumb.save(buffer, 'JPEG', quality=88)
        return base64.b64encode(buffer.getvalue()).decode('ascii')


def update_preview(path, samples):
    original = path.read_text(encoding='utf-8')
    if '<code>uncertain_normal</code>' in original:
        return
    cards = []
    for record in samples:
        condition = record['condition']
        title = 'Shared image, clean input' if not record['number_of_typos'] else 'Shared image, two typos and two corruptions'
        query = escape(record['query'])
        clean = '' if not record['number_of_typos'] else f'<p><strong>Clean query</strong> {escape(record["original_query"])}</p>'
        techniques = ', '.join(escape(item['name'].replace('_', ' ')) for item in record['applied_transformations'])
        corruptions = f'<p><strong>Image techniques</strong> {techniques}</p>' if techniques else ''
        linked = ', '.join(escape(item['title']) for item in record['image_candidate_articles'])
        cards.append(f'<article><h2>{title}</h2><p class="meta"><code>{condition}</code> · 100 records</p>'
                     f'<p class="query">{query}</p>{clean}<p><strong>Intended answer</strong> {escape(record["answer"]["title"])}</p>'
                     f'<figure><img src="data:image/jpeg;base64,{thumbnail(record)}" alt="Shared evaluation image"></figure>'
                     f'{corruptions}<details><summary>Articles sharing the source image</summary><p>{linked}</p></details></article>')
    page = original.replace('each of the ten conditions', 'each of the twelve conditions')
    assert '</main>' in page
    write_text(path, page.replace('</main>', '\n'.join(cards) + '\n</main>', 1))


def update_guides(evaluation, manifest):
    shared_count = len({slot['image_id'] for slot in manifest})
    reused = len(manifest) - shared_count
    original_flags = sum(load_json(path).get('query_quality', {}).get('status') == 'review_required'
                         for path in (BENCHMARK/'json').glob('*/*.json'))
    section = '## Shared-image extension'
    extension = f'''{section}

The extension adds 200 records to the 1,800-record base benchmark. Both conditions use source images linked to at least two articles. Each question targets one of the linked articles. The extension has 200 distinct target articles and {shared_count} distinct source images. {reused} sources appear once per extension condition, with different targets and questions. Source images are distinct within each new condition.

| Condition | Records | Text | Image |
| --- | ---: | --- | --- |
| `uncertain_normal` | 100 | Clean question | Shared, unaltered image |
| `uncertain_typo_corruption` | 100 | Exactly two typo edits | Shared image with two seeded corruption techniques |

The two text-only questions flagged for McKinley Park and Acasta Gneiss were replaced. The four reported image-bearing records were retained by request. The automated review sampled excerpts from the highest-overlap image-linked and full-text candidates. Review also included targeted source-checked rewrites. Semantic uniqueness across the whole corpus still requires human review.
'''
    json_fields = '''Each shared-image JSON includes `image_candidate_articles` (IDs and titles for every linked article), `image.linked_article_count`, `image_reused_across_conditions`, and `disambiguation_source` (`text_query`). The top-level `data` contains the base64 input image, and `sha256` verifies its bytes. The clean question and typo edits occupy the same fields as in the main benchmark. `local_retrieval_screen.automated_competitor_review` records the model's verdict on the clean clue where used. `competing_articles_reviewed` names the articles whose excerpts it received. Rewritten clues identify the alternatives checked under `reported_alternatives_reviewed`. Semantic uniqueness remains subject to human review.
'''
    parquet_fields = '''The two new Parquets include `linked_article_count`, `image_candidate_articles` (a JSON string), `image_reused_across_conditions`, and `disambiguation_source`. The evaluation-relative `image_path` leads to the same merged JSON that holds the question and its base64 image bytes. For corrupted inputs, `original_image_path` resolves to the clean source image in the dataset. Technique names and parameters use the regular corruption fields. `external_source_urls` is a JSON list of any supplementary source links also recorded in the JSON evidence.
'''
    for root in (BENCHMARK, evaluation/'explanation'):
        route = 'shared_evaluation/hybrid' if root == BENCHMARK else 'hybrid'
        locations = f'Find the two conditions at `{route}/uncertain_normal/` and `{route}/uncertain_typo_corruption/`. Each contains `json/` and `parquet/`. Repair and extension commands are documented in `requirements.md`.\n'
        for name, addition in {'README.md': extension, 'FILE_LOCATIONS.md': extension + '\n' + locations,
                               'JSON_RECORDS.md': section + '\n\n' + json_fields,
                               'PARQUET_COLUMNS.md': section + '\n\n' + parquet_fields}.items():
            path = root/name
            original = text = path.read_text(encoding='utf-8')
            if name == 'README.md':
                text = re.sub(r'\b\d+ query records have generation-quality warnings\.',
                              f'{original_flags} query records have generation-quality warnings.', text)
            if section not in text:
                text = text.rstrip() + '\n\n' + addition
            if text != original:
                write_text(path, text)
    pair = next(slot['image_id'] for slot in manifest if slot['reused_across_new_conditions'])
    samples = []
    for condition in SHARED:
        frame = pd.read_parquet(evaluation/'hybrid'/condition/'parquet'/f'{condition}.parquet')
        selected = frame[frame['source_image_id'] == pair].iloc[0]
        samples.append(load_json(evaluation/selected['image_path']))
    update_preview(BENCHMARK/'Preview.html', samples)
    update_preview(evaluation/'explanation'/'Preview.html', samples)
    requirements = (benchmark.ROOT/'requirements.md').read_text(encoding='utf-8')
    write_text(evaluation/'explanation'/'requirements.md', requirements)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repairs-only', action='store_true')
    parser.add_argument('--evaluation', type=Path, help='Publish verified records to this Drive evaluation directory.')
    parser.add_argument('--generate', action='store_true', help='Generate and screen the shared-image questions.')
    parser.add_argument('--prepare-images', action='store_true', help='Prepare the shared-image payloads locally.')
    parser.add_argument('--publish-shared', action='store_true', help='Publish completed shared-image records.')
    args = parser.parse_args()
    articles = pd.read_parquet(benchmark.DATASET_ROOT / 'usable_articles.parquet')
    articles_by_id = {row['article_id']: row for row in articles.to_dict(orient='records')}
    index = lookup_index(articles)
    if args.repairs_only or (args.evaluation and not args.publish_shared):
        repaired = stage_repairs(articles_by_id, index)
        if args.evaluation:
            assert args.evaluation.is_dir()
            publish_repairs(repaired, args.evaluation)
    if args.repairs_only:
        return
    manifest_path = STAGING/'shared_manifest.json'
    if manifest_path.is_file():
        manifest = load_json(manifest_path)
    else:
        links = pd.read_parquet(benchmark.DATASET_ROOT / 'usable_article_images.parquet')
        prior = load_json(BENCHMARK / '.staging' / 'selection_manifest.json')
        previous_targets = {row['article_id'] for key in ('query_slots', 'image_slots') for row in prior[key]}
        manifest = shared_assignments(links, previous_targets)
        benchmark.write_json(manifest_path, manifest)
    print(f'{len(manifest)} distinct target articles and {len({s["image_id"] for s in manifest})} source images', flush=True)
    if args.generate:
        generate_shared(manifest, articles_by_id, index)
    if args.prepare_images:
        prepare_images(manifest)
    if args.publish_shared:
        if not args.evaluation or not args.evaluation.is_dir():
            parser.error('--publish-shared requires --evaluation to name an existing directory')
        export_shared(manifest, args.evaluation, articles_by_id, index)


if __name__ == '__main__':
    main()

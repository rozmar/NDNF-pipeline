#%% experimenters
import os
import re
import glob
import pandas as pd
#import ndnf_pipeline.lab as lab
from .. import lab, environment
from ..utils import metadata_check, ogr
from datetime import datetime
from datetime import timedelta
import numpy as np

# The sensor placement log uses 'IEM' for the institute; lab.Institute uses 'KOKI'
# for the same place (Institute of Experimental Medicine, Budapest). Add more
# aliases here if other spreadsheets use different abbreviations.
_SENSOR_INSTITUTE_ALIASES = {
    'IEM': 'KOKI',
}

# Synced from Google Drive like the other metadata spreadsheets (see
# ndnf_pipeline.utils.google_notebook.update_metadata), which saves each tab as
# '<Spreadsheet Name>_<Tab Name>.csv'
_SENSOR_LOCATIONS_FILENAME = 'NDNF sensor locations_Sheet1.csv'

# Sensor summary files are named like 'NDNF-_3_2026-06_summary.csv' -> sensor
# NDNF-#3, month 2026-06.
_SENSOR_RECORDING_FILENAME_RE = re.compile(r'NDNF-?_?#?(\d+)_(\d{4}-\d{2})_summary\.csv$')

# channel prefixes as they appear in the summary CSV header, e.g. 'Temperature_avg'
_SENSOR_CHANNELS = ['Temperature', 'Humidity', 'Light', 'Voltage', 'WIFI RSSI']
def _to_float_or_none(value):
    """Convert a spreadsheet cell to float, treating blanks/'-' placeholders as None."""
    if pd.isna(value):
        return None
    value_str = str(value).strip()
    if value_str in ('', '-'):
        return None
    return float(value_str)

def _print_error(message):
    print('\033[91mERROR: {}\033[0m'.format(message))   # red

def ingest_metadata(dj, ogr_answers=None):
    """ogr_answers: from metadata_check.run_check; the check is run here if they are not given."""
    if ogr_answers is None:
        ogr_answers = metadata_check.run_check(dj.config)
    ingest_experimenters(dj)
    ingest_rigs(dj)
    ingest_devices_and_calibrations(dj)
    ingest_viruses(dj)
    ingest_mouse_lines(dj)
    ingest_surgeries(dj, ogr_answers)
    ingest_death(dj)
    ingest_water_restriction(dj)
    ingest_environment(dj)

def ingest_experimenters(dj):
    metadata_path = dj.config['path.metadata']
    df_experimenters = pd.read_csv(metadata_path+'NDNF experimenters_People.csv')
    experimenterdata = list()
    for experimenter in df_experimenters.iterrows():
        experimenter = experimenter[1]
        dictnow = {'user_name':experimenter['ID'],'full_name':'{} {}'.format(experimenter['First Name'],experimenter['Last Name'])}
        experimenterdata.append(dictnow)
    print('adding experimenters') 
    for experimenternow in experimenterdata:
        try:
            lab.Person().insert1(experimenternow)
        except dj.errors.DuplicateError:
            pass

def ingest_rigs(dj):
    metadata_path = dj.config['path.metadata']
    df_rigs = pd.read_csv(metadata_path+'NDNF experimenters_Rigs.csv')
    rigdata = list()
    rigstatedata = list()
    for rig in df_rigs.iterrows():
        rig = rig[1]
        dictnow = {'rig':rig['Rig ID'],
                   'rig_update_date':rig['Date'],
                   'building':rig['Building'],
                   'room':rig['Room'],
                   'rig_description':rig['Description']}
        rigstatedata.append(dictnow)
        rigdata.append({'rig':rig['Rig ID'],
                        'institute_id': rig['Institute']})

    print('adding rigs')
    for rignow in rigdata:
        try:
            lab.Rig.insert1(rignow)
        except dj.errors.DuplicateError:
            pass
    for rignow in rigstatedata:
        try:
            lab.Rig.RigState().insert1(rignow)
        except dj.errors.DuplicateError:
            pass


def ingest_viruses(dj):
    metadata_path = dj.config['path.metadata']
    df_virus_stocks = pd.read_csv(metadata_path+'NDNF viruses plasmids_Virus stocks.csv')

    virusdata = list()
    serotypedata = list()
    for virus in df_virus_stocks.iterrows():
        virus = virus[1]
        if type(virus['Remarks']) != str:
            virus['Remarks'] = ''
        dictnow = {'virus_id':virus['Virus ID'],
                    'virus_source':virus['Origin'],
                    'serotype':virus['Virus Serotype'],
                    'user_name':virus['Name'],
                    'virus_name':virus['Virus Name'],
                    'titer':virus['Titer'],
                    'order_date':virus['Production Date'],
                    'addgene_id':virus['Addgene#'],
                    'lot_number':virus['Order#/LOT#'],
                    'virus_remarks':virus['Remarks']}
        virusdata.append(dictnow)
        dictnow = {'serotype':virus['Virus Serotype']}

        serotypedata.append(dictnow)
    #%
    print('adding Viruses and Serotypes')
    for virusnow,serotypenow in zip(virusdata,serotypedata):
        try:
            lab.Serotype().insert1(serotypenow)
        except dj.errors.DuplicateError:
            pass
        try:
            lab.Virus().insert1(virusnow)
        except dj.errors.DuplicateError:
            pass
    #%% add solutions and virus aliquots
    df_virus_solutions = pd.read_csv(metadata_path+'NDNF viruses plasmids_Solutions.csv')
    solutiondata = list()
    solutioncomponentdata = list()
    for solution in df_virus_solutions.iterrows():
        solution = solution[1]
        if type(solution['Remarks']) != str:
            solution['Remarks'] = ''
        
        dictnow = {'solution_id':solution['Solution ID'],
                'user_name':solution['Name'],
                    'prep_date':solution['Prep date'],
                    'solution_remarks':solution['Remarks']}
        solutiondata.append(dictnow)
        ingredient_counter = 1
        while 'Ingredient_{}'.format(ingredient_counter) in solution.keys():
            ingredient = solution['Ingredient_{}'.format(ingredient_counter)]
            amount = solution['Amount_{}'.format(ingredient_counter)]
            if type(ingredient) == str and type(amount) == str:
                dictcomponentnow = {'solution_id':solution['Solution ID'],
                                    'ingredient':ingredient,
                                    'amount':amount}
                solutioncomponentdata.append(dictcomponentnow)
            ingredient_counter += 1
    print('adding solutions')
    for solutionnow in solutiondata:
        try:
            lab.Solution().insert1(solutionnow)
        except dj.errors.DuplicateError:
            pass
    for solutioncomponentnow in solutioncomponentdata:
        try:
            lab.Solution.SolutionComponent().insert1(solutioncomponentnow)
        except dj.errors.DuplicateError:
            pass

    #%% add virus aliquots
    df_virus_aliquots = pd.read_csv(metadata_path+'NDNF viruses plasmids_Virus aliquots.csv')
    virusaliquotdata = list()
    for virusaliquot in df_virus_aliquots.iterrows():
        virusaliquot = virusaliquot[1]
        if type(virusaliquot['Remarks']) != str:
            virusaliquot['Remarks'] = ''
        
        dictnow = {'virus_id':virusaliquot['Origin ID'],
                    'virus_aliquot_id':virusaliquot['Aliquot ID'],
                    'dilution':virusaliquot['Dilution factor'],
                    'prep_date':virusaliquot['Dilution date'],
                    'virus_aliquot_remarks':virusaliquot['Remarks']}
        if type(virusaliquot['Solution used']) == str:
            dictnow['solution_id'] = virusaliquot['Solution used']
        else:
            dictnow['solution_id'] = None
        if dictnow['solution_id'].strip(' ') == 'none' or dictnow['solution_id'].strip(' ')=='-':
            dictnow['solution_id'] = None
        virusaliquotdata.append(dictnow)
    for virusaliquotnow in virusaliquotdata:
        try:
            lab.VirusAliquot().insert1(virusaliquotnow)
        except dj.errors.DuplicateError:
            pass

    #%%% add virus mixtures
    df_virus_mixtures = pd.read_csv(metadata_path+'NDNF viruses plasmids_Virus mixtures.csv')
    virusmixturedata = list()
    virusmixturepartdata = list()
    for virusmixture in df_virus_mixtures.iterrows():
        virusmixture = virusmixture[1]
        if type(virusmixture['Remarks']) != str:
            virusmixture['Remarks'] = ''
        
        dictnow = {'virus_mixture_id':virusmixture['Mixture ID'],
                    'prep_date':virusmixture['Mixture date'],
                    'virus_mixture_remarks':virusmixture['Remarks']}
        virusmixturedata.append(dictnow)
        part_counter = 1
        while 'Origin ID {}'.format(part_counter) in virusmixture.keys():
            virus_aliquot = virusmixture['Origin ID {}'.format(part_counter)]
            
            if type(virus_aliquot) == str:
                virus_aliquot_dict = (lab.VirusAliquot & {'virus_aliquot_id': virus_aliquot}).fetch1()
                dictpartnow = {'virus_mixture_id':virusmixture['Mixture ID'],
                            'virus_id':virus_aliquot_dict['virus_id'],
                                'virus_aliquot_id':virus_aliquot_dict['virus_aliquot_id'],
                                'fraction':virusmixture['Fraction {}'.format(part_counter)]}
                virusmixturepartdata.append(dictpartnow)
            part_counter += 1
    for virusmixturenow in virusmixturedata:
        try:
            lab.VirusMixture().insert1(virusmixturenow)
        except dj.errors.DuplicateError:
            pass
    for virusmixturepartnow in virusmixturepartdata:
        try:
            lab.VirusMixture.VirusMixturePart().insert1(virusmixturepartnow)
        except dj.errors.DuplicateError:
            pass

def ingest_mouse_lines(dj):
    df_mouselines = pd.read_csv(dj.config['path.metadata']+'NDNF animals_Mouse lines.csv')
    for mouseline in df_mouselines.iterrows():
        mouseline = mouseline[1]
        mouselinedata = {
                'mouse_line': str(mouseline['Mouse Line ID']).strip(),
                'line_description': mouseline['Mouse Line Description'],
                'jax_stock_number': mouseline['JAX#'] if not pd.isna(mouseline['JAX#']) else None,
                }
        try:
            lab.MouseLine().insert1(mouselinedata)
        except dj.errors.DuplicateError:
            pass
#
def _use_ogr_data(subjectdata, lineage_list, animal):
    """The subject and its lineage with the values of OGR (animal: ogr.parse_answer), reporting every
    difference from the sheet."""
    subject_id = subjectdata['subject_id']
    sheet_dob = subjectdata['date_of_birth'] and metadata_check.parse_date(subjectdata['date_of_birth'])
    for field, sheet_value in (('date_of_birth', sheet_dob), ('sex', subjectdata['sex'])):
        if sheet_value != animal[field]:
            _print_error('{} {}: {} in the sheet, {} in OGR - using OGR'.format(
                subject_id, field, subjectdata[field], animal[field]))
    subjectdata = {**subjectdata, 'date_of_birth': animal['date_of_birth'], 'sex': animal['sex'],
                   'institutional_id': animal['id']}
    if animal['unknown_lines'] or not animal['lines']:
        _print_error('{}: OGR mouse line(s) {} not in MOUSE_LINES of ndnf_pipeline/utils/ogr.py - '
                     'using the mouse lines of the sheet'.format(subject_id, animal['unknown_lines']))
        return subjectdata, lineage_list, False
    sheet_lines = {lineage['mouse_line'] for lineage in lineage_list}
    if sheet_lines != set(animal['lines']):
        _print_error('{} mouse lines: {} in the sheet, {} in OGR - using OGR'.format(
            subject_id, sorted(sheet_lines), sorted(animal['lines'])))
    lineage_list = [{'subject_id': subject_id, 'mouse_line': line, 'zygosity': zygosity}
                    for line, zygosity in animal['lines'].items()]
    return subjectdata, lineage_list, True

def _correct_stored_subject(dj, subjectdata, lineage_list, lines_from_ogr):
    """Bring a subject that is already in the database in line with OGR. Only called with OGR data, so
    that ingesting from the csv while OGR is down never overwrites values that came from OGR."""
    key = {'subject_id': subjectdata['subject_id']}
    stored = (lab.Subject & key).fetch1()
    changes = {field: subjectdata[field] for field in ('date_of_birth', 'sex', 'institutional_id')
               if stored[field] != subjectdata[field]}
    wrong_lines = []
    if lines_from_ogr:
        wanted = {lineage['mouse_line']: lineage['zygosity'] for lineage in lineage_list}
        wrong_lines = [row for row in (lab.Subject.Lineage & key).fetch(as_dict=True)
                       if wanted.get(row['mouse_line']) != row['zygosity']]
    if not changes and not wrong_lines:
        return
    with dj.conn().transaction:   # the corrected lines are inserted here too: all or nothing
        if changes:
            lab.Subject.update1({**key, **changes})
        for row in wrong_lines:
            (lab.Subject.Lineage & {**key, 'mouse_line': row['mouse_line']}).delete_quick()
        if wrong_lines:
            lab.Subject.Lineage.insert(lineage_list, skip_duplicates=True)
    for field, value in changes.items():
        print('corrected {} {}: {} -> {}'.format(key['subject_id'], field, stored[field], value))
    if wrong_lines:
        print('corrected {} mouse lines: {} -> {}'.format(
            key['subject_id'], ', '.join('{mouse_line} ({zygosity})'.format(**row) for row in wrong_lines),
            ', '.join('{mouse_line} ({zygosity})'.format(**row) for row in lineage_list)))

def ingest_surgeries(dj, ogr_answers=None):
    """ogr_answers: from metadata_check.fetch_ogr_answers (asked here if not given). Birth date, sex, animal ID and mouse
    lines come from there; from the csv for animals OGR has no answer for."""
    if ogr_answers is None:
        ogr_answers, _ = metadata_check.fetch_ogr_answers(dj.config)
    print('adding surgeries and stuff')
    df_surgery = pd.read_csv(dj.config['path.metadata']+'NDNF procedures_Surgeries.csv')
    df_surgery = df_surgery[1:] # skip explanation row
    for item in df_surgery.iterrows():
        item = item[1]
        if pd.isna(item['project']):
            print('ERROR: animal {} has no project in "NDNF procedures_Surgeries.csv" - '
                  'skipping subject and its surgeries.'.format(item['Mouse ID']))
            continue
        if item['project'].strip().lower() not in ['behavior','marker gene hunt']:
            continue
        subjectdata = {
                'subject_id': item['Mouse ID'],
                'institutional_id': item['animal#'],
                'institute_id': item['Institute'],
                #'cage_number': item['cage#'],
                'date_of_birth': item['DOB'] if not pd.isna(item['DOB']) else None,
                'sex': item['sex'],
                'user_name': item['Surgeon (1)'] if not pd.isna(item['Surgeon (1)']) else None,
                }
        lineage_list = []
        genotypeidx = 1
        while 'genotype_'+str(genotypeidx) in item.keys():
            genotype_val = item['genotype_'+str(genotypeidx)]
            if type(genotype_val) == str:
                genotype_val = genotype_val.strip()
            if type(genotype_val) == str and genotype_val != '' and genotype_val != '-':
                lineage_list.append( {'subject_id':subjectdata['subject_id'],
                                    'mouse_line':genotype_val,
                                    'zygosity':'Unknown'} )
            genotypeidx += 1
        answer = ogr_answers.get(str(item['animal#']).strip(), {})
        lines_from_ogr = False
        if 'data' in answer:
            subjectdata, lineage_list, lines_from_ogr = _use_ogr_data(subjectdata, lineage_list, answer['data'])
        elif 'error' in answer:
            _print_error('{} ({}): {} - using the csv'.format(item['Mouse ID'], item['animal#'], answer['error']))
        missing_fields = [key for key, val in subjectdata.items() if key not in ('user_name', 'date_of_birth') and pd.isna(val)]
        if missing_fields:
            print('ERROR: animal {} is missing required field(s) {} in "NDNF procedures_Surgeries.csv" - '
                  'skipping subject and its surgeries.'.format(item['Mouse ID'], missing_fields))
            continue
        if lines_from_ogr:
            for lineage in lineage_list:   # OGR knows a line that is not in "NDNF animals_Mouse lines.csv"
                if len(lab.MouseLine() & {'mouse_line': lineage['mouse_line']}) == 0:
                    _print_error('mouse line {} is not in "NDNF animals_Mouse lines.csv" - adding it from OGR'.format(
                        lineage['mouse_line']))
                    lab.MouseLine().insert1({'mouse_line': lineage['mouse_line'],
                                             'line_description': 'added from OGR, not described in the sheet'})
        try:
            lab.Subject().insert1(subjectdata)
        except dj.errors.DuplicateError:
            if 'data' in answer:
                _correct_stored_subject(dj, subjectdata, lineage_list, lines_from_ogr)
        for lineage in lineage_list:
            if len(lab.MouseLine() & {'mouse_line': lineage['mouse_line']}) == 0:
                print('ERROR: mouse line "{}" (animal {}) is not registered in MouseLine - '
                      'check for typos/whitespace or add it to "NDNF animals_Mouse lines.csv". Skipping.'.format(
                          lineage['mouse_line'], item['animal#']))
                continue
            try:
                lab.Subject.Lineage().insert1(lineage)
            except dj.errors.DuplicateError:
                pass
        surgeryidx = 1
        while 'surgery date ('+str(surgeryidx)+')' in item.keys() and item['surgery date ('+str(surgeryidx)+')'] and type(item['surgery date ('+str(surgeryidx)+')']) == str:
            missing_fields = [field for field in ('surgery time', 'surgery length (min)')
                              if pd.isna(item[field+' ('+str(surgeryidx)+')'])]
            if missing_fields:
                print('ERROR: animal {} surgery {} is missing {} in "NDNF procedures_Surgeries.csv" - '
                      'skipping this surgery and its procedures.'.format(item['Mouse ID'], surgeryidx, missing_fields))
                surgeryidx += 1
                continue
            start_time = datetime.strptime(item['surgery date ('+str(surgeryidx)+')']+' '+item['surgery time ('+str(surgeryidx)+')'],'%Y/%m/%d %H:%M')
            end_time = start_time + timedelta(minutes = int(item['surgery length (min) ('+str(surgeryidx)+')']))
            surgerydata = {
                'surgery_id': surgeryidx,
                'subject_id':item['Mouse ID'],
                'user_name': item['Surgeon (1)'],
                'date':start_time.date(),
                'start_time': start_time,
                'end_time': end_time,
                'surgery_description': item['surgery type ('+str(surgeryidx)+')'],
                'surgery_notes':str(item['surgery comments ('+str(surgeryidx)+')'])
                }
            
            try:
                lab.Surgery().insert1(surgerydata)
            except dj.errors.DuplicateError:
                pass
            if surgeryidx == 1:
                # the sheet's (misspelled) 'weigth' column: weight at the time of the first procedure
                surgery_weight = _to_float_or_none(item.get('weigth', item.get('weight')))
                if surgery_weight is not None:
                    weight_key = {'subject_id': item['Mouse ID'], 'surgery_id': 1}
                    stored = (lab.Surgery.SurgeryWeight & weight_key).fetch('surgery_weight')
                    if not len(stored):
                        lab.Surgery.SurgeryWeight.insert1({**weight_key, 'surgery_weight': surgery_weight})
                    elif round(float(stored[0]), 2) != round(surgery_weight, 2):
                        print('updating surgery weight of {}: {} -> {}'.format(item['Mouse ID'], stored[0], surgery_weight))
                        lab.Surgery.SurgeryWeight.update1({**weight_key, 'surgery_weight': surgery_weight})
            #checking craniotomies
            #%

            cranioidx = 1
            while 'craniotomy diameter ('+str(cranioidx)+')' in item.keys() and item['craniotomy diameter ('+str(cranioidx)+')'] and (type(item['craniotomy surgery id ('+str(cranioidx)+')']) == int or type(item['craniotomy surgery id ('+str(cranioidx)+')']) == float):
                if item['craniotomy surgery id ('+str(cranioidx)+')'] == surgeryidx:
                    craniotomydata = { # this is not right here
                            'surgery_id': surgeryidx,
                            'subject_id':item['Mouse ID'],
                            'procedure_id':cranioidx,
                            'skull_reference':item['craniotomy reference ('+str(cranioidx)+')'],
                            'ml_location':item['craniotomy lateral ('+str(cranioidx)+')'],
                            'ap_location':item['craniotomy anterior ('+str(cranioidx)+')'],
                            'surgery_procedure_description': 'craniotomy: ' + str(item['craniotomy comments ('+str(cranioidx)+')']),
                            }
                    try:
                        lab.Surgery.Craniotomy().insert1(craniotomydata)
                    except dj.errors.DuplicateError:
                        pass
                cranioidx += 1
            virusinjidx = 1
            while 'virus inj surgery id ('+str(virusinjidx)+')' in item.keys() and item['virus inj virus id ('+str(virusinjidx)+')'] and item['virus inj surgery id ('+str(virusinjidx)+')']:
                if item['virus inj surgery id ('+str(virusinjidx)+')'] == surgeryidx:
                    injection_num = []
                    if '[' in str(item['virus inj ML coordinate ('+str(virusinjidx)+')']):
                        virus_ml_locations = eval(item['virus inj ML coordinate ('+str(virusinjidx)+')'])
                        injection_num.append(len(virus_ml_locations))
                    else:
                        virus_ml_locations = [int(item['virus inj ML coordinate ('+str(virusinjidx)+')'])]
                    if '[' in str(item['virus inj AP coordinate ('+str(virusinjidx)+')']):
                        virus_ap_locations = eval(item['virus inj AP coordinate ('+str(virusinjidx)+')'])
                        injection_num.append(len(virus_ap_locations))
                    else:
                        virus_ap_locations = [int(item['virus inj AP coordinate ('+str(virusinjidx)+')'])]
                    if '[' in str(item['virus inj DV coordinate ('+str(virusinjidx)+')']):
                        virus_dv_locations = eval(item['virus inj DV coordinate ('+str(virusinjidx)+')'])
                        injection_num.append(len(virus_dv_locations))
                    else:
                        virus_dv_locations = [int(item['virus inj DV coordinate ('+str(virusinjidx)+')'])]
                    if '[' in str(item['virus inj volume (nl) ('+str(virusinjidx)+')']):
                        virus_volumes = eval(item['virus inj volume (nl) ('+str(virusinjidx)+')'])
                        injection_num.append(len(virus_volumes))
                    else:
                        virus_volumes = [int(item['virus inj volume (nl) ('+str(virusinjidx)+')'])]
                    if '[' in item['virus inj virus id ('+str(virusinjidx)+')']:
                        virus_ids = eval(item['virus inj virus id ('+str(virusinjidx)+')'])
                        injection_num.append(len(virus_ids))
                    else:
                        virus_ids = [item['virus inj virus id ('+str(virusinjidx)+')']]
                    burrhole = item['virus inj burrhole (T/F) ('+str(virusinjidx)+')']
                    
                    if len(np.unique(injection_num)) > 1:
                        raise ValueError('Mismatch in number of virus injection parameters for animal ', item['Mouse ID'], ' surgery ', surgeryidx, ' injection ', virusinjidx)
                    else:
                        injection_num = injection_num[0]

                    if len(virus_ml_locations) != injection_num:
                        virus_ml_locations = virus_ml_locations * injection_num
                    if len(virus_ap_locations) != injection_num:
                        virus_ap_locations = virus_ap_locations * injection_num
                    if len(virus_dv_locations) != injection_num:
                        virus_dv_locations = virus_dv_locations * injection_num
                    if len(virus_volumes) != injection_num:     
                        virus_volumes = virus_volumes * injection_num
                    if len(virus_ids) != injection_num:
                        virus_ids = virus_ids * injection_num   

                    virus_ap_ml_reference = item['virus inj APML reference ('+str(virusinjidx)+')']
                    virus_dv_reference = item['virus inj DV reference ('+str(virusinjidx)+')']
                    if virus_dv_reference in ['dura','Dura','DURA','surface of the brain','Surface of the brain']:
                        virus_dv_reference = 'dura'
                    virus_ap_direction = item['virus inj AP direction ('+str(virusinjidx)+')']
                    virus_ml_direction = item['virus inj ML direction ('+str(virusinjidx)+')']
                    virus_dv_direction = item['virus inj DV direction ('+str(virusinjidx)+')']
                    
                    for virus_ml_location,virus_ap_location,virus_dv_location,virus_volume,virus_id in zip(virus_ml_locations,virus_ap_locations,virus_dv_locations,virus_volumes,virus_ids):
                        injidx = len(lab.Surgery.VirusInjection() & surgerydata) +1
                        coordinatesystemdata =  {'ap_ml_reference':virus_ap_ml_reference,
                                            'dv_reference':virus_dv_reference,
                                            'ap_direction':virus_ap_direction,
                                            'ml_direction':virus_ml_direction,
                                            'dv_direction':virus_dv_direction}
                        coordinatedata = {'ap_location':virus_ap_location,
                                            'ml_location':virus_ml_location,
                                            'dv_location':virus_dv_location,
                        }  
                        coordinatedata.update(coordinatesystemdata)
                        try:
                            lab.CoordinateSystem().insert1(coordinatesystemdata)
                        except dj.errors.DuplicateError:
                            pass
                        try:
                            lab.Coordinate().insert1(coordinatedata)
                        except dj.errors.DuplicateError:
                            pass
                        

                        virusinjdata = {
                                'surgery_id': surgeryidx,
                                'subject_id':item['Mouse ID'],
                                'injection_id':injidx,
                                #'virus_id':virus_id,
                                'volume':virus_volume,
                                'virus_injection_remarks': 'virus injection: ' + str(item['virus inj comments ('+str(virusinjidx)+')']),
                                }
                        virusinjdata.update(coordinatedata)
                        if burrhole in [True,'T','t','True','TRUE',1]:
                            burrholeid = len(lab.Surgery.BurrHole() & surgerydata)+1
                            virusinjdata['burrhole_id'] = burrholeid
                            burrholedata = {
                                'surgery_id': surgeryidx,
                                'subject_id':item['Mouse ID'],
                                'burrhole_id':burrholeid,
                                'burrhole_description' : '',
                                'burrhole_notes':'',
                                }
                            burrholecoordinatesystemdata = coordinatesystemdata.copy()
                            burrholecoordinatesystemdata['dv_direction'] = 'DV'
                            burrholecoordinatesystemdata['dv_reference'] = 'dura'

                            burrholecoordinatedata = coordinatedata.copy()
                            burrholecoordinatedata['dv_location'] = 0
                            burrholecoordinatedata['dv_direction'] = 'DV'
                            burrholecoordinatedata['dv_reference'] = 'dura'
                            try:
                                lab.CoordinateSystem().insert1(burrholecoordinatesystemdata)
                            except dj.errors.DuplicateError:
                                pass
                            try:
                                lab.Coordinate().insert1(burrholecoordinatedata)
                            except dj.errors.DuplicateError:
                                pass
                            burrholedata.update(burrholecoordinatedata)

                            virusinjdata['burrhole_id'] = burrholeid
                            try:
                                lab.Surgery.BurrHole().insert1(burrholedata)
                            except dj.errors.DuplicateError:
                                pass


                        else:
                            virusinjdata['craniotomy_id'] = item['virus inj craniotomy id ('+str(virusinjidx)+')']
                        try:
                            lab.Surgery.VirusInjection().insert1(virusinjdata)
                        except dj.errors.DuplicateError:
                            pass
                        # let's add the virus itself. 
                        # if a virus mixture was used:
                        if len(lab.VirusMixture() & {'virus_mixture_id':virus_id})>0:
                            virusmixturedict = (lab.VirusMixture & {'virus_mixture_id': virus_id}).fetch1()
                            virusmixtureparts = lab.VirusMixture.VirusMixturePart & {'virus_mixture_id': virus_id}
                            for part in virusmixtureparts.fetch(as_dict=True):
                                virusaliquotdict = (lab.VirusAliquot & {'virus_aliquot_id': part['virus_aliquot_id']}).fetch1()
                                virusdict = (lab.Virus & {'virus_id': virusaliquotdict['virus_id']}).fetch1()
                                viruscomponentdata = {
                                    'surgery_id': surgeryidx,
                                    'subject_id':item['Mouse ID'],
                                    'injection_id':injidx,
                                    'virus_id': virusaliquotdict['virus_id'],
                                    'effective_titer': (virusdict['titer']/virusaliquotdict['dilution']) * part['fraction'] ,
                                }
        
                                try:
                                    lab.Surgery.VirusComponent().insert1(viruscomponentdata,ignore_extra_fields=True)
                                except dj.errors.DuplicateError:
                                    pass





                virusinjidx += 1    
            #%
            
            surgeryidx += 1

def _parse_sheet_date(value):
    # 'YYYY/MM/DD' dates of the experimenters sheets; None for empty / '-' / unparseable
    if value is None or pd.isna(value) or str(value).strip() in ('', '-'):
        return None
    try:
        return datetime.strptime(str(value).strip(), '%Y/%m/%d').date()
    except ValueError:
        return None

def ingest_devices_and_calibrations(dj):

    print('adding devices')
    lab.DeviceType.insert(lab.DeviceType.contents, skip_duplicates=True)
    metadata_path = dj.config['path.metadata']
    df_devices = pd.read_csv(metadata_path + 'NDNF experimenters_Devices.csv')
    known_rigs = set(lab.Rig().fetch('rig'))
    reported_missing_rigs = set()

    def _rig_is_registered(rig, sheet):
        if rig in known_rigs:
            return True
        if (rig, sheet) not in reported_missing_rigs:
            print('ERROR: rig "{}" is used in "{}" but is not registered in "NDNF experimenters_Rigs.csv" - '
                  'skipping its devices.'.format(rig, sheet))
            reported_missing_rigs.add((rig, sheet))
        return False

    for _, row in df_devices.iterrows():
        if not _rig_is_registered(row['Rig ID'], 'NDNF experimenters_Devices.csv'):
            continue
        device_dict = {
            'rig':         row['Rig ID'],
            'device':      row['Device name'],
            'device_type': str(row['Device type']).lower().replace(' ', '_'),
            'description': str(row['Description']) if not pd.isna(row['Description']) else '',
            'device_dict': {},
        }
        try:
            lab.Device().insert1(device_dict)
        except dj.errors.DuplicateError:
            pass
        installation_date = _parse_sheet_date(row['Device added date'])
        if installation_date is None:
            print('no valid "Device added date" for {} {}: {!r}'.format(row['Rig ID'], row['Device name'], row['Device added date']))
            continue
        installation = {'rig': row['Rig ID'], 'device': row['Device name'], 'installation_date': installation_date,
                        'removal_date': _parse_sheet_date(row.get('Device removed date')),
                        'installation_notes': device_dict['description'][:256]}
        stored = lab.Device.DeviceInstallation & {k: installation[k] for k in ['rig', 'device', 'installation_date']}
        if not stored:
            lab.Device.DeviceInstallation.insert1(installation)
        else:
            previous = stored.fetch1()
            if previous['removal_date'] != installation['removal_date'] or previous['installation_notes'] != installation['installation_notes']:
                print('updating installation {}'.format(installation))
                lab.Device.DeviceInstallation.update1(installation)

    df_calibrations = pd.read_csv(dj.config['path.metadata']+'NDNF experimenters_Calibration.csv')
    for index, row in df_calibrations.iterrows():
        
        rig = row['Rig ID']
        device = row['Device name']
        if not _rig_is_registered(rig, 'NDNF experimenters_Calibration.csv'):
            continue
        device_dictionary = {'rig': rig,
                            'device': device,
                            'device_type': 'load_cell',
                            'description': '',
                            'device_dict': {},
                            }
        try:
            lab.Device().insert1(device_dictionary)
        except dj.errors.DuplicateError:
            pass
        calibration_date = datetime.strptime(row['Calibration date'], '%Y/%m/%d').date()
        calibration_id = len((lab.Device.DeviceCalibration()&{'rig': rig,'device':device}))+1
        if device == 'LoadCell':
            if len((lab.Device.DeviceCalibration()&{'rig': rig,'device':device,'calibration_date':calibration_date})) >0:
                continue # already ingested
            calibration_dict = {}
            for ax in [0,1,2]:
                if row['Axis {} g'.format(ax)] in ['','-']:
                    continue
                calibration_dict[ax] = {'g':eval(row['Axis {} g'.format(ax)]),
                                'vals':eval(row['Axis {} vals'.format(ax)]),
                                'direction':row['Axis {} direction'.format(ax)]}
            calibration_dict_out = {'rig': rig,
                                    'device': device,
                                    'calibration_date': calibration_date,
                                # 'calibration_details': '',
                                    'calibration_dict':calibration_dict,
                                }
            try:
                lab.Device.DeviceCalibration().insert1(calibration_dict_out)
            except dj.errors.DuplicateError:
                pass
        else:
            print('Unknown device type for calibration ingestion: ', device)

# Surgery-sheet columns describing water restriction epochs, e.g.
# 'water restriction start date (2)', 'water restriction start weight (2)',
# 'water restriction end date (2)'. The number in parentheses is the epoch.
_WR_COLUMN_RE = re.compile(r'^\s*water restriction (start date|start weight|end date)\s*\((\d+)\)\s*$',
                           re.IGNORECASE)


def _wr_epoch_columns(columns):
    """Map epoch number -> {'start date': col, 'start weight': col, 'end date': col} from the surgery sheet header."""
    epochs = {}
    for col in columns:
        match = _WR_COLUMN_RE.match(str(col))
        if match:
            epochs.setdefault(int(match.group(2)), {})[match.group(1).lower()] = col
    return dict(sorted(epochs.items()))


def _parse_wr_date(value):
    """Parse a 'year/month/day' spreadsheet cell; None if blank or unparseable."""
    if pd.isna(value) or str(value).strip() in ('', '-'):
        return None
    try:
        return datetime.strptime(str(value).strip(), '%Y/%m/%d').date()
    except ValueError:
        return None


def ingest_water_restriction(dj):
    """
    Returns the rows that could not be ingested, as a list of messages: rows of a mouse or an
    experimenter that is not in the database yet (they are added by ingest_surgeries /
    ingest_experimenters), or without a weight / with an invalid number. The rest is ingested regardless.
    """
    print('adding water restriction info')
    problems = []

    def skip(message):
        _print_error(message)
        problems.append(message)

    known_subjects = set(lab.Subject().fetch('subject_id'))
    known_people = set(lab.Person().fetch('user_name'))
    metadata_path = dj.config['path.metadata']
    df_surgery = pd.read_csv(metadata_path + 'NDNF procedures_Surgeries.csv')
    df_surgery = df_surgery[1:]  # skip explanation row
    epoch_columns = _wr_epoch_columns(df_surgery.columns)

    # --- WaterRestriction master + WaterRestrictionEnd, one entry per epoch ---
    for _, item in df_surgery.iterrows():
        subject_id = item['Mouse ID']
        if not isinstance(subject_id, str):
            continue
        for epoch, cols in epoch_columns.items():
            if 'start date' not in cols or 'start weight' not in cols:
                continue
            start_date_val = item.get(cols['start date'])
            if pd.isna(start_date_val) or str(start_date_val).strip() in ('', '-'):
                continue
            wr_start_date = _parse_wr_date(start_date_val)
            if wr_start_date is None:
                print(f"Skipping invalid WR start date for {subject_id} epoch {epoch}: {start_date_val}")
                continue
            wr_start_weight = _to_float_or_none(item.get(cols['start weight']))
            if wr_start_weight is None:
                print(f"Skipping WR epoch {epoch} for {subject_id}: no start weight")
                continue
            if subject_id not in known_subjects:
                skip(f'{subject_id} is not in the database yet, skipping its water restriction epoch {epoch}')
                continue
            wr_key = {'subject_id': subject_id, 'water_restriction_epoch_id': f'WR{epoch:02d}'}
            try:
                lab.WaterRestriction().insert1({**wr_key,
                                                'wr_start_date': wr_start_date,
                                                'wr_start_weight': wr_start_weight})
            except dj.errors.DuplicateError:
                pass

            end_date_val = item.get(cols['end date']) if 'end date' in cols else None
            wr_end_date = _parse_wr_date(end_date_val)
            if wr_end_date is None:
                if not (end_date_val is None or pd.isna(end_date_val) or str(end_date_val).strip() in ('', '-')):
                    print(f"Skipping invalid WR end date for {subject_id} epoch {epoch}: {end_date_val}")
                continue  # epoch still active
            if wr_end_date < wr_start_date:
                print(f"WR end date before start date for {subject_id} epoch {epoch}, skipping end date")
                continue
            try:
                lab.WaterRestrictionEnd().insert1({**wr_key, 'wr_end_date': wr_end_date})
            except dj.errors.DuplicateError:
                pass

    # epochs per subject, to assign each log row to the epoch it falls in
    wr_start = lab.WaterRestriction().fetch('subject_id', 'water_restriction_epoch_id', 'wr_start_date', as_dict=True)
    wr_end = {(r['subject_id'], r['water_restriction_epoch_id']): r['wr_end_date']
              for r in lab.WaterRestrictionEnd().fetch(as_dict=True)}
    epochs_by_subject = {}
    for r in wr_start:
        epochs_by_subject.setdefault(r['subject_id'], []).append(
            (r['wr_start_date'], wr_end.get((r['subject_id'], r['water_restriction_epoch_id'])), r['water_restriction_epoch_id']))

    # --- WaterRestrictionLog part table from dedicated CSV ---
    df_wr = pd.read_csv(metadata_path + 'NDNF procedures_Water Restriction.csv')
    existing_logs = {(r['subject_id'], r['water_restriction_epoch_id'], r['log_datetime']): r
                     for r in lab.WaterRestriction.WaterRestrictionLog().fetch(as_dict=True)}
    for _, row in df_wr.iterrows():
        subject_id = row['Mouse ID']
        if not isinstance(subject_id, str):
            continue

        try:
            log_datetime = datetime.strptime(str(row['Timestamp']).strip(), '%m/%d/%Y %H:%M:%S')
        except ValueError:
            print(f"Skipping invalid timestamp for {subject_id}: {row['Timestamp']}")
            continue

        # the epoch this log row belongs to: started on/before the log date and
        # not yet ended (end date inclusive); latest start wins if they overlap
        log_date = log_datetime.date()
        matching = [(start, wr_id) for start, end, wr_id in epochs_by_subject.get(subject_id, [])
                    if start <= log_date and (end is None or log_date <= end)]
        if not matching:
            print(f'No WaterRestriction epoch for {subject_id} on {log_date}, skipping log row')
            continue
        water_restriction_epoch_id = max(matching)[1]

        experimenter = row['Experimenter']
        if str(experimenter) not in known_people:
            skip(f'Unknown experimenter "{experimenter}", skipping the log row of {subject_id} at {log_datetime}')
            continue
        try:
            weight = _to_float_or_none(row['Weight (g)'])
            water_given = _to_float_or_none(row['Water given (ml)']) or 0.0
            water_earned = _to_float_or_none(row.get('Water earned during the task (ml)'))
            weight_after_watering = _to_float_or_none(row['Final Weight (g)'])
        except ValueError as exc:
            skip(f'Invalid number ({exc}), skipping the log row of {subject_id} at {log_datetime}')
            continue
        if weight is None:
            skip(f'No weight, skipping the log row of {subject_id} at {log_datetime}')
            continue
        if weight_after_watering is None and (water_given or water_earned):
            # not weighed after watering: assume all water given + earned in the task was drunk
            weight_after_watering = round(weight + water_given + (water_earned or 0.0), 2)
        log_dict = {
            'subject_id':            subject_id,
            'water_restriction_epoch_id':  water_restriction_epoch_id,
            'log_datetime':          log_datetime,
            'user_name':             str(experimenter),# if not pd.isna(experimenter) else None,
            'weight':                weight,
            'weight_after_watering': weight_after_watering,
            'water_given':           water_given,
            'water_earned':          water_earned,
            'notes':                 str(row['Notes']) if not pd.isna(row['Notes']) else '',
        }
        key = (subject_id, water_restriction_epoch_id, log_datetime)
        if key in existing_logs:
            _update_wr_log_if_changed(existing_logs[key], log_dict)
            continue
        try:
            lab.WaterRestriction.WaterRestrictionLog().insert1(log_dict)
        except dj.errors.DuplicateError:
            pass
    return problems


def _update_wr_log_if_changed(existing, log_dict):
    """Bring an existing log row in line with the sheet (e.g. a value filled in or corrected later)."""
    key = {k: log_dict[k] for k in ('subject_id', 'water_restriction_epoch_id', 'log_datetime')}
    for field in ('weight', 'weight_after_watering', 'water_given', 'water_earned', 'notes'):
        old, new = existing[field], log_dict[field]
        if field == 'notes':
            changed = (old or '') != (new or '')
        elif old is None or new is None:
            changed = (old is None) != (new is None)
        else:   # compare at the precision the table stores
            decimals = 2 if field.startswith('weight') else 3
            changed = round(float(old), decimals) != round(float(new), decimals)
        if changed:
            lab.WaterRestriction.WaterRestrictionLog.update1({**key, field: new})
            print(f"updated {key['subject_id']} {key['log_datetime']} {field}: {old} -> {new}")


def ingest_death(dj):
    print('adding subject death info')
    df_surgery = pd.read_csv(dj.config['path.metadata']+'NDNF procedures_Surgeries.csv')
    df_surgery = df_surgery[1:] # skip explanation row
    
    for item in df_surgery.iterrows():
        item = item[1]
        if pd.isna(item['Death date']) or str(item['Death date']).strip() == '' or str(item['Death date']).strip() == '-':
            continue
            
        try:
            death_date = datetime.strptime(str(item['Death date']), '%Y/%m/%d').date()
        except (ValueError, TypeError):
            print(f"Skipping invalid date format for animal {item['Mouse ID']}: {item['Death date']}")
            continue
        
        death_cause_val = 'unknown'
        if not pd.isna(item['Death cause']):
             death_cause_val = item['Death cause']
             # handle possible whitespace
             death_cause_val = death_cause_val.strip()
        
        # Valid enums: 'perfusion', 'natural', 'euthanasia', 'accident', 'unknown', 'other'
        valid_causes = ['perfusion', 'natural', 'euthanasia', 'accident', 'unknown', 'other']
        if death_cause_val not in valid_causes:
            death_cause_val = 'other' # fallback

        death_data = {
            'subject_id': item['Mouse ID'],
            'death_date': death_date,
            'death_cause': death_cause_val,
            'death_reason': item['Death reason'] if not pd.isna(item['Death reason']) else 'unknown',
            'perfusion_protocol': item['Perfusion protocol'] if not pd.isna(item['Perfusion protocol']) else None,
            'perfusion_comment': item['Perfusion comment'] if not pd.isna(item['Perfusion comment']) else None,
        }
        try:
            lab.SubjectDeath().insert1(death_data)
        except dj.errors.DuplicateError:
            pass # already inserted
        except Exception as e:
            print(f"Error inserting death info for animal {item['Mouse ID']}: {e}")


def ingest_environment(dj):
    ingest_sensor_placements(dj)
    ingest_sensor_recordings(dj)


def ingest_sensor_placements(dj):
    """
    Parses the sensor placement/location log (one row per time a sensor was
    moved) and populates environment.EnvSensor + environment.EnvSensor.EnvSensorPlacement
    (EnvSensorPlacement is a Part table of EnvSensor).

    Expected columns: Sensor ID, Institute, Building, Room, Sensor location,
    Rig, Date, Comment
    """
    metadata_path = dj.config['path.metadata']
    df_locations = pd.read_csv(metadata_path + _SENSOR_LOCATIONS_FILENAME)

    print('adding environment sensors and placements')
    for _, row in df_locations.iterrows():
        sensor_id = row['Sensor ID']

        try:
            environment.EnvSensor().insert1({'sensor_id': sensor_id})
        except dj.errors.DuplicateError:
            pass

        institute_id = row['Institute']
        institute_id = _SENSOR_INSTITUTE_ALIASES.get(institute_id, institute_id)
        if len(lab.Institute() & {'institute_id': institute_id}) == 0:
            print(f'Unknown institute "{row["Institute"]}" for sensor {sensor_id}, skipping placement row')
            continue

        try:
            placement_date = datetime.strptime(str(row['Date']).strip(), '%Y/%m/%d').date()
        except ValueError:
            print(f'Skipping invalid placement date for sensor {sensor_id}: {row["Date"]}')
            continue

        rig = row['Rig']
        if not isinstance(rig, str) or rig.strip() in ('', '-'):
            rig = None
        else:
            rig = rig.strip()
            if len(lab.Rig() & {'rig': rig}) == 0:
                print(f'Unknown rig "{rig}" for sensor {sensor_id}, storing placement without rig link')
                rig = None

        placementdata = {
            'sensor_id':            sensor_id,
            'placement_date':       placement_date,
            'institute_id':         institute_id,
            'building':             row['Building'],
            'room':                 str(row['Room']),
            'location_description': row['Sensor location'] if not pd.isna(row['Sensor location']) else '',
            'rig':                  rig,
            'placement_comment':    row['Comment'] if not pd.isna(row['Comment']) else '',
        }
        try:
            environment.EnvSensor.EnvSensorPlacement().insert1(placementdata)
        except dj.errors.DuplicateError:
            pass


def ingest_sensor_recordings(dj):
    """
    Parses hourly summary CSVs exported from the sensor dashboard, one file
    per sensor per month, named like 'NDNF-_3_2026-06_summary.csv'.

    Expects columns: datetime, <Channel>_avg, <Channel>_min, <Channel>_max,
    <Channel>_count for each channel in _SENSOR_CHANNELS.
    """
    environment.EnvSensorChannel.insert(environment.EnvSensorChannel.contents, skip_duplicates=True)

    data_path = os.path.join(dj.config['path.metadata'], 'environment_sensors')
    files = sorted(glob.glob(os.path.join(data_path, '*_summary.csv')))

    for file_path in files:
        fname = os.path.basename(file_path)
        match = _SENSOR_RECORDING_FILENAME_RE.search(fname)
        if not match:
            print(f'Could not parse sensor id / month from filename "{fname}", skipping')
            continue
        sensor_id = 'NDNF-#{}'.format(match.group(1))

        if len(environment.EnvSensor() & {'sensor_id': sensor_id}) == 0:
            print(f'No EnvSensor entry for {sensor_id} (from file {fname}); '
                  f'run ingest_sensor_placements first, skipping')
            continue

        df = pd.read_csv(file_path)
        df['datetime'] = pd.to_datetime(df['datetime'], utc=True)

        # skip datetimes already ingested for this sensor
        existing_datetimes = set(
            (environment.EnvSensorRecording() & {'sensor_id': sensor_id}).fetch('recording_datetime'))

        recording_dict_list = []
        channel_dict_list = []
        for _, row in df.iterrows():
            recording_datetime = row['datetime'].to_pydatetime().replace(tzinfo=None)  # store as UTC-naive
            if recording_datetime in existing_datetimes:
                continue

            row_channel_dicts = []
            for channel in _SENSOR_CHANNELS:
                avg_col = f'{channel}_avg'
                if avg_col not in row or pd.isna(row[avg_col]):
                    continue
                row_channel_dicts.append({
                    'sensor_id':          sensor_id,
                    'recording_datetime': recording_datetime,
                    'channel_name':       channel.replace(' ', '_'),
                    'value_avg':          float(row[avg_col]),
                    'value_min':          float(row[f'{channel}_min']),
                    'value_max':          float(row[f'{channel}_max']),
                    'sample_count':       int(row[f'{channel}_count']),
                })
            if not row_channel_dicts:
                continue

            recording_dict_list.append({
                'sensor_id':          sensor_id,
                'recording_datetime': recording_datetime,
            })
            channel_dict_list.extend(row_channel_dicts)

        if not recording_dict_list:
            print(f'no new recordings for {sensor_id} in {fname}')
            continue

        print(f'adding {len(recording_dict_list)} recordings for {sensor_id} from {fname}')
        with dj.conn().transaction:
            environment.EnvSensorRecording().insert(recording_dict_list, skip_duplicates=True)
            environment.EnvSensorRecording.Channel().insert(channel_dict_list, skip_duplicates=True)
            dj.conn().ping()
import pickle
from os import path as osp
from pathlib import Path
from typing import Union

import numpy as np

from omegaconf import DictConfig
from omegaconf import OmegaConf

def turn_fullpose_into_parts(fullpose, surface_model_type):
    res = {'root_orient': fullpose[:, :3]}
    if 'smpl' in surface_model_type:
        res['pose_body'] = fullpose[:, 3:66]
    elif np.any([text in surface_model_type for text in ['animal', 'object']]):
        res['pose_body'] = fullpose[:, 3:]

    if 'smplh' in surface_model_type:
        res['pose_hand'] = fullpose[:, 66:]
    elif 'smplx' in surface_model_type:
        res['pose_hand'] = fullpose[:, 75:]
        res['pose_jaw'] = fullpose[:, 66:69]
        res['pose_eye'] = fullpose[:, 69:75]
    elif 'mano' in surface_model_type:
        res['pose_hand'] = fullpose[:, 3:]
    return res

# @staticmethod
def load_as_amass_npz(stageii_pkl_data_or_fname: Union[dict, Union[str, Path]],
                        stageii_npz_fname: Union[str, Path] = None,
                        stagei_npz_fname: Union[str, Path] = None,
                        include_markers: bool = False,
                        include_extra_details: bool=False,
                        ) -> dict:
    """

    :param stageii_pkl_data_or_fname:
    :param stageii_npz_fname:
    :param stagei_npz_fname:
    :param include_markers:
    :return:
    """
    # setup_mosh_omegaconf_resolvers() # this method could be called on its own

    if isinstance(stageii_pkl_data_or_fname, dict):
        stageii_pkl_data = stageii_pkl_data_or_fname
    else:
        # try:
        stageii_pkl_data = pickle.load(open(stageii_pkl_data_or_fname, 'rb'))
        # except UnicodeDecodeError:
        #     return MoSh.load_as_amass_npz_legacy(stageii_pkl_data_or_fname, stageii_npz_fname, stagei_npz_fname,
        #                                             include_markers)

    cfg = stageii_pkl_data['stageii_debug_details']['cfg']
    if not isinstance(cfg, DictConfig):
        cfg = OmegaConf.create(cfg)

    # if not mo['ps']['optimize_dynamics']: print 'does not have dynamics: %s'%mosh_path
    stageii_npz_data = {
        'gender': cfg['surface_model']['gender'],
        'surface_model_type': cfg['surface_model']['type'],

        'mocap_frame_rate': stageii_pkl_data['stageii_debug_details']['mocap_frame_rate'],
        'mocap_time_length': stageii_pkl_data['stageii_debug_details']['mocap_time_length'],

        'markers_latent': stageii_pkl_data['markers_latent'],
        'latent_labels': stageii_pkl_data['latent_labels'],
        'markers_latent_vids': stageii_pkl_data['markers_latent_vids'],

        'trans': stageii_pkl_data['trans'],
        'poses': stageii_pkl_data['fullpose'],
    }
    if include_extra_details:
        stageii_npz_data['surface_model_fname'] = cfg['surface_model']['fname']
    if 'v_template' in stageii_pkl_data['stagei_debug_details']:
        stageii_npz_data['v_template'] = stageii_pkl_data['stagei_debug_details']['v_template']

    if cfg.moshpp.optimize_betas:
        stageii_npz_data['betas'] = stageii_pkl_data['betas'][:cfg['surface_model']['num_betas']]
        stageii_npz_data['num_betas'] = cfg['surface_model']['num_betas']

    if cfg.moshpp.optimize_dynamics:
        stageii_npz_data['dmpls'] = stageii_pkl_data['dmpls'][:cfg['surface_model']['num_dmpls']]
        stageii_npz_data['num_dmpls'] = cfg['surface_model']['num_dmpls']

    if cfg.moshpp.optimize_face:
        stageii_npz_data['expression'] = stageii_pkl_data['expression'][:,:cfg['surface_model']['num_expressions']]
        stageii_npz_data['num_expressions'] = cfg['surface_model']['num_expressions']

    part_based_pose = turn_fullpose_into_parts(stageii_pkl_data['fullpose'], cfg['surface_model']['type'])
    stageii_npz_data.update(part_based_pose)

    if include_markers:
        stageii_npz_data['markers'] = stageii_pkl_data['stageii_debug_details']['markers_orig']
        stageii_npz_data['labels'] = stageii_pkl_data['stageii_debug_details']['labels_orig']

        stageii_npz_data['markers_obs'] = stageii_pkl_data['stageii_debug_details']['markers_obs']
        stageii_npz_data['labels_obs'] = stageii_pkl_data['stageii_debug_details']['labels_obs']

        stageii_npz_data['markers_sim'] = stageii_pkl_data['stageii_debug_details']['markers_sim']
        stageii_npz_data['marker_meta'] = stageii_pkl_data['marker_meta']

        stageii_npz_data['num_markers'] = stageii_npz_data['markers'].shape[1]

    if stageii_npz_fname:
        if not osp.exists(stageii_npz_fname):
            np.savez(makepath(stageii_npz_fname, isfile=True), **stageii_npz_data)
            logger.info(f'created amass_stageii_npz_fname: {stageii_npz_fname}')

        if stagei_npz_fname is None:
            stagei_npz_fname = osp.join(osp.dirname(stageii_npz_fname),
                                        f"{cfg['surface_model']['gender']}_stagei.npz")
        if not osp.exists(stagei_npz_fname):
            np.savez(makepath(stagei_npz_fname, isfile=True), **{k: v for k, v in stageii_npz_data.items()
                                                                    if k in ['gender',
                                                                            'surface_model_type',
                                                                            'markers_latent',
                                                                            'latent_labels',
                                                                            'markers_latent_vids',
                                                                            'betas',
                                                                            'v_template']})

            logger.info(f'created amass_stagei_npz_fname: {stagei_npz_fname}')

    return stageii_npz_data
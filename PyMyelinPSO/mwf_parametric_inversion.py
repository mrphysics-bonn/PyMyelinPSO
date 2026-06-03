# -*- coding: utf-8 -*-
"""
Module to perform the single or joint local inversion of T2 and T2s.
Local inversion is perform with Levenberg Marquart algorithm.
"""

import os
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from   scipy.optimize import lsq_linear
from   sklearn.preprocessing import normalize

from   mwf_modeling import mwf_analysis

# check for pymp
import importlib.util
pymp_spec = importlib.util.find_spec("pymp")
pymp_found = pymp_spec is not None
if pymp_found:
    import pymp
    print(' using pymp module for parallelization')
    class progress_helper: #helper class for code compatibility with multiprocessing module
        def __init__(self,value):
            self.value = value

else:
    import multiprocessing
    print(' using multiprocessing module for parallelization')


float_formatter = "{:.2f}".format
np.set_printoptions(formatter={'float_kind': float_formatter})


class mwfParametricInversion:

    def __init__(self, param_dict, mwf_analysis):
        """ Construct."""
        self.mwf_analysis = mwf_analysis
        self.get_and_check_parameters(param_dict)
        self.set_inversion_parameters(param_dict)
        self.prepare_inversion_data()
        self.invert_over_voxels()
        self.save_niftii(param_dict)
        self.plot_results(param_dict)

    def get_and_check_parameters(self, param_dict):
        if param_dict['signal_type'] not in ['T2', 'T2S', 'joint']:
            raise RuntimeError('Signal_type must be either T2, T2S or joint.')
        else:
            self.signal_type = param_dict['signal_type']
            print(f"Inversion type: {self.signal_type}")
        if param_dict['model_component'] not in ['Gaussian', '3Diracs']:
            raise RuntimeError(
                'model_component must be either Gaussian or 3Diracs.')
        else:
            self.T2_components = param_dict['model_component']
        if self.T2_components == "3Diracs" and self.signal_type != 'T2S':
            raise NotImplementedError(
                '3Diracs model is only implemented for T2S inversion.')
        self.T2S_complex = param_dict['T2S_complex']
        if self.T2S_complex and self.signal_type == 'T2':
            print('Phase matching not compatible with T2 inversion.' +
                  'Computation will continue without phase matching.')
            self.T2S_complex = False

    def set_inversion_parameters(self, param_dict):
        """Set values for the inversion:
            - model bounds and initial model
            - number of iterations for the non-linear inversion
            - damping to be added to the hessian
            - regularization factor """

        if self.signal_type == 'joint':
            self.n_model_parameters = 11
# orig values from Sego's paper
#            self.model_bounds = [
#                (5, 35), (0.2, 5), (60, 180), (0.2, 3), (0.2, 5), (0, 0.85),
#                (5, 20), (0.2, 5), (45, 180), (0.2, 3), (0.2, 5)]
            self.model_bounds = [
                (10, 25), (0.799, 0.801), (60, 100), (0.799, 0.801), (0.1, 5), (0, 0.85),
                ( 5, 25), (0.799, 0.801), (45, 100), (0.799, 0.801), (0.1, 5)]
            self.perturb = [1, 0.5, 1, 0.5, 0.05, 0.05,
                            1, 0.5, 1, 0.5, 0.05]
            self.T2_weight = param_dict['joint_T2_weight']
        elif self.T2_components == '3Diracs':
            self.n_model_parameters = 6
            self.model_bounds = [(1, 35), (45, 180), (45, 180),
                                 (0.01, 10),  (0.01, 10), (0, 0.85)]
            self.initial_model = [10, 55, 75, 2, 2, 0.1]
            self.regularization = [0.05, 0.05, 0.05,
                                   0.01, 0.01, 0.01]
        else:
            self.n_model_parameters = 6
            self.model_bounds = [(5, 35), (0.2, 5), (45, 180),
                                  (0.2, 5), (0.2, 5), (0, 0.85)]
            self.perturb = [1, 0.5, 1, 0.5, 0.05, 0.05]

        if self.T2S_complex:
            self.n_model_parameters += 3
            # orig values from Sego's paper
            # self.model_bounds.extend([(-75, 75), (-25, 25), (-15, 15)])
            self.model_bounds.extend([(-75, 75), (-75, 75), (-180, 180)])
            self.perturb.extend([1, 1, 0.5])     # [1, 1, 0.5]
            self.phase_weight = 1
            
        self.set_initial_model(param_dict)
        self.set_regularization(param_dict)
        self.regul = True
        
        self.T2S_frequency_shift = False
        if self.T2S_frequency_shift:
            self.n_model_parameters += 1
            self.model_bounds.append((-75, 75))
            self.perturb.append(1)
            self.initial_model.append(-5)
            self.regularization.append(0.01)

        self.n_iters = param_dict['n_iters']
        self.hessian_damping = 0.01

    def set_initial_model(self, param_dict):
        # Default values
        initial_model = {'T2': [], 'T2S': [], 'joint': []}
        initial_model['T2'] = [18, 0.2, 80, 0.2, 2, 0.1]
        initial_model['T2S'] = [10, 0.2, 60, 0.2, 1, 0.1]
        initial_model['joint'] = [18, 0.2, 80, 0.2, 2, 0.1, 10, 0.2, 60, 0.2, 1]
        if param_dict['initial_model']:
            if len(param_dict['initial_model']) != self.n_model_parameters:
                raise RuntimeError(
                f'initial_model should be of size {self.n_model_parameters}.')
            else:
                self.initial_model = param_dict['initial_model']
        else:
            self.initial_model = initial_model[self.signal_type]
            if self.T2S_complex:
                self.initial_model.extend([-5, 0, 3])

    def set_regularization(self, param_dict):
        # Default values
        regularization = {'T2': [], 'T2S': [], 'joint': []}
        regularization['T2'] = [0.005, 0.01, 0.005, 0.01, 0.01, 0.01]
        regularization['T2S'] = [0.01, 0.01, 0.01, 0.01, 0.01, 0.01]
        regularization['joint'] = [0.005, 0.01, 0.005, 0.01, 0.01, 0.01,
                                   0.01, 0.01, 0.01, 0.01, 0.01]
        if param_dict['regularization']:
            if len(param_dict['regularization']) != self.n_model_parameters:
                raise RuntimeError(
                f'regularization should be of size {self.n_model_parameters}.')
            else:
                self.regularization = param_dict['regularization']
        else:
            self.regularization = regularization[self.signal_type]
            if self.T2S_complex:
                self.regularization.extend([0.01, 0, 0])

    def prepare_inversion_data(self):
        """ Get observed curves and prepare result arrays."""
        self.observed_data = {}
        self.n_obs_data = 0
        self.system_matrix = {}
        if self.signal_type in ['T2S', 'joint']:
            self.observed_data['T2S'] = self.mwf_analysis.data.slice['T2S']
            self.n_obs_data = self.mwf_analysis.sig_n_pts['T2S']
            self.system_matrix['T2S'] = self.mwf_analysis.sm['T2S'][:, :, 0]
            map_shape = np.shape(self.observed_data['T2S'])
            if self.T2S_complex:
                self.observed_data['CT2S'] = np.unwrap(np.angle(
                    self.mwf_analysis.data.slice['CT2S']))
                self.n_obs_data *= 2
        if self.signal_type in ['T2', 'joint']:
            self.observed_data['T2'] = self.mwf_analysis.data.slice['T2']
            self.n_obs_data += self.mwf_analysis.sig_n_pts['T2']
            map_shape = np.shape(self.observed_data['T2'])
        self.n_observations = self.n_obs_data
        if self.regul:
            self.n_observations = self.n_obs_data + self.n_model_parameters

        self.down_sampling = 1
        self.dim_x = int(map_shape[0]/self.down_sampling)
        self.dim_y = int(map_shape[1]/self.down_sampling)

        self.inverted_model = np.zeros(
            (self.dim_x, self.dim_y, self.n_model_parameters))
        self.final_cost = np.zeros((self.dim_x, self.dim_y))

    def invert_over_voxels(self, verbose=True):
        """Loop over the voxels in x direction in a parallelized way."""
        if verbose:
            print('Computing mwf map: axis|slice_num =',
                  self.mwf_analysis.data.axis, '|',
                  self.mwf_analysis.data.slice_num)
        #parallelization with pymp
        if pymp_found:
            inv_mod  = pymp.shared.array( (self.dim_x, self.dim_y, self.n_model_parameters), dtype='double')
            fin_cost = pymp.shared.array( (self.dim_x, self.dim_y), dtype='double')
            progress = pymp.shared.array((1,), dtype='uint8')
            self.progress = progress_helper(progress)
            self.n_voxels = progress_helper(0)
            nprocs   = os.cpu_count()
            with pymp.Parallel(max(1,nprocs-2)) as p:
                for i in p.range(0, self.dim_x):
                    dummy, inv_mod[i], fin_cost[i] = self.inner_loop(i)
                self.inverted_model = inv_mod
                self.final_cost     = fin_cost
        #parallelization with multiprocessing            
        else:
            with multiprocessing.Manager() as manager:
                self.progress = manager.Value('i', 0)
                self.n_voxels = manager.Value('i', 0)
                with multiprocessing.Pool(processes=os.cpu_count()) as pool:
                    for x, y_models, y_costs in pool.map_async(
                            self.inner_loop, range(self.dim_x)).get():
                        self.inverted_model[x] = y_models
                        self.final_cost[x] = y_costs

    def inner_loop(self, x):
        """ Loop over the voxels and perform the inversion."""
        self.progress.value = self.progress.value + 1
        # if (np.mod(self.progress.value, 10) == 0):
        #     print(f'progress: {self.progress.value} / {self.dim_x}', flush=True)
        y_models = np.zeros((self.dim_y, self.n_model_parameters))
        y_costs = np.zeros((self.dim_y, ))
        for y in range(self.dim_y):
            if self.mwf_analysis.data.msk[
                    self.down_sampling*x, self.down_sampling*y] == 1:
                self.n_voxels.value = self.n_voxels.value + 1
                y_models[y], y_costs[y] = self.local_inversion(x, y)
        return x, y_models, y_costs

    def local_inversion(self, x, y):
        """
        Perform a linearization of the optimisation problem,
        and solve it with a least-square inversion.
        x,y: indexes of the current voxel.
        """
        if self.signal_type in ['T2', 'joint']:
            n_fs = np.argmin(np.abs(self.mwf_analysis.b1_grid -
                             self.mwf_analysis.data.slice['B1'][
                                 self.down_sampling*x, self.down_sampling*y]))
            self.system_matrix['T2'] = self.mwf_analysis.sm['T2'][:, :, n_fs]

        model = self.initial_model
        model = np.array(model).reshape((self.n_model_parameters, 1))
        modeled_decay = self.compute_modeled_decay(model)

        if self.signal_type == "joint":
            observed_t2_decay = self.normalize_obs_decay('T2', x, y)
            observed_t2s_decay = self.normalize_obs_decay('T2S', x, y)
            if self.T2S_complex:
                observed_phase = self.observed_data['CT2S'][
                    self.down_sampling*x, self.down_sampling*y, :]
                observed_t2s_decay = np.concatenate(
                    (observed_t2s_decay, observed_phase))
            observed_decay = np.concatenate(
                (observed_t2_decay, observed_t2s_decay))
        else:
            observed_decay = self.normalize_obs_decay(self.signal_type, x, y)
            if self.T2S_complex:
                observed_phase = self.observed_data['CT2S'][
                    self.down_sampling*x, self.down_sampling*y, :]
                observed_decay = np.concatenate(
                    (observed_decay, observed_phase))
        diff_decay = modeled_decay - observed_decay

        for i in range(self.n_iters):
            if self.signal_type == "joint":
                n_te_t2 = self.mwf_analysis.sig_n_pts['T2S']
                diff_decay[:self.mwf_analysis.sig_n_pts['T2']] *= self.T2_weight
            if self.T2S_complex:
                n_te = self.mwf_analysis.sig_n_pts['T2S']
                if self.signal_type == "joint":
                    diff_decay[n_te_t2+n_te:n_te_t2+2*n_te] *= self.phase_weight
                else:
                    diff_decay[n_te:2*n_te] *= self.phase_weight
            if self.regul:
                # regul_term = np.zeros((self.n_model_parameters,))
                regul_term = model.ravel() - np.array(self.initial_model)
                regul_term *= np.array(self.regularization)
                diff_decay = np.append(diff_decay, regul_term)
            jacobian, jacobian_norm = self.compute_jacobian(
                modeled_decay, model)
            model_update = self.solve_bounded_lsq_problem(
                diff_decay, jacobian, jacobian_norm, model)
            model += model_update

            modeled_decay = self.compute_modeled_decay(model)
            diff_decay = modeled_decay - observed_decay
            cost = np.linalg.norm(diff_decay)/self.n_obs_data
            # if cost < 0.001:
            #     break
        return model.reshape(-1), cost

    def normalize_obs_decay(self, signal_type, x, y):
        """Normalize the decay curve to set the maximum amplitude to one.
        signal_type: data to be inverted (T2, T2S or joint)
        x,y: indexes of the current voxel. """
        observed_decay = self.observed_data[signal_type][
            self.down_sampling*x, self.down_sampling*y, :]
        if np.max(np.abs(observed_decay)) == 0.0:
            print('DIVISON BY ZERO!!!')
        return observed_decay / np.max(np.abs(observed_decay))

    def compute_modeled_decay(self, model):
        """Perform forward modeling to compute the decay curve.
        model: np array with model parameters."""
        if self.signal_type == "joint":
            t2s_model = np.append(model[6:11], model[5])
            if self.T2S_complex:
                t2s_model = np.append(t2s_model, model[11:])
            modeled_decay = np.concatenate((
                self.mwf_analysis.compute_decay_curve(
                    model[0:6], self.system_matrix['T2'], "T2"),
                self.mwf_analysis.compute_decay_curve(
                    t2s_model, self.system_matrix['T2S'], "T2S",
                    T2S_complex=self.T2S_complex,
                    T2S_frequency_shift=self.T2S_frequency_shift)))
        else:
            modeled_decay = self.mwf_analysis.compute_decay_curve(
                model,
                self.system_matrix[self.signal_type],
                self.signal_type,
                model_component=self.T2_components,
                T2S_complex=self.T2S_complex,
                T2S_frequency_shift=self.T2S_frequency_shift)
        return modeled_decay

    def compute_jacobian(self, modeled_decay, model, normalize_jac=True):
        """ Compute jacobian with model parameter derivatives.
        modeled_decay: decay curve computed from the current model
        model: np array with model parameters
        normalize_jac: if True, jacobian columns are normalized"""
        jacobian = np.zeros((self.n_observations, self.n_model_parameters))

        if self.T2_components == "3Diracs":
            self.compute_dirac_t2s_derivatives(jacobian, model)
        else:
            for param_index in range(self.n_model_parameters):
                finite_diff_step = np.zeros((self.n_model_parameters, 1))
                finite_diff_step[param_index] = self.perturb[param_index]
                self.fill_jacobian(jacobian, param_index, model,
                                   finite_diff_step, modeled_decay)
        if normalize_jac:
            jacobian_norm = np.linalg.norm(jacobian, axis=0)
            jacobian = normalize(jacobian, axis=0, norm='l2')
            return jacobian, jacobian_norm
        else:
            return jacobian

    def compute_dirac_t2s_derivatives(self, jacobian, model):
        """Compute analytical derivatives of multi exponential decay
        jacobian: jacobian matrix (2D np array)
        model: np array with model parameters"""
        exp_fast = np.exp(-self.mwf_analysis.tsig["T2S"]/model[0])
        exp_slow = np.exp(-self.mwf_analysis.tsig["T2S"]/model[1])
        exp_slow2 = np.exp(-self.mwf_analysis.tsig["T2S"]/model[2])
        ampl_fast = (model[3]+model[4])*model[5]/(1-model[5])
        n_obs_data = self.n_observations
        if self.regul:
            n_obs_data -= self.n_model_parameters
        jacobian[:n_obs_data, 0] = (self.mwf_analysis.tsig["T2S"] /
                                    (model[0]**2))*ampl_fast*exp_fast
        jacobian[:n_obs_data, 1] = (self.mwf_analysis.tsig["T2S"] /
                                    (model[1]**2))*model[3]*exp_slow
        jacobian[:n_obs_data, 2] = (self.mwf_analysis.tsig["T2S"] /
                                    (model[2]**2))*model[4]*exp_slow2
        jacobian[:n_obs_data, 3] = model[5]/(1-model[5])*exp_fast + exp_slow
        jacobian[:n_obs_data, 4] = model[5]/(1-model[5])*exp_fast + exp_slow2
        jacobian[:n_obs_data, 5] = (
            model[3] + model[4]) / ((1 - model[5])**2) * exp_fast
        if self.regul:
            for param_index in range(self.n_model_parameters):
                jacobian[n_obs_data+param_index,
                         param_index] = self.regularization[param_index]

    def fill_jacobian(
            self, jacobian, param_index, model, finite_diff_step, modeled_decay):
        """Fill jacobian with objecitve function partial derivatives."""
        if self.signal_type == "joint":
            jacobian[:self.n_obs_data, param_index] = self.comp_derivative_joint(
                model, finite_diff_step, modeled_decay)
        else:
            jacobian[:self.n_obs_data, param_index] = self.compute_derivative(
                model, finite_diff_step, self.signal_type, modeled_decay)
            if self.T2S_complex:
                n_te = self.mwf_analysis.sig_n_pts['T2S']
                jacobian[n_te:2*n_te, :] *=  self.phase_weight
        if self.regul:
            jacobian[self.n_obs_data+param_index,
                     param_index] = self.regularization[param_index]

    def comp_derivative_joint(self, model, finite_diff_step, decay):
        """ Compute derivative by finite difference."""
        perturbed_decay_t2 = self.mwf_analysis.compute_decay_curve(
            (model+finite_diff_step)[0:6], self.system_matrix['T2'], 'T2')
        t2s_perturb_model = np.append((model+finite_diff_step)[6:11],
                                      (model+finite_diff_step)[5])
        if self.T2S_complex:
            t2s_perturb_model = np.append(t2s_perturb_model,
                                          (model+finite_diff_step)[11:])
        perturbed_decay_t2s = self.mwf_analysis.compute_decay_curve(
            t2s_perturb_model,
            self.system_matrix['T2S'], 'T2S',
            T2S_complex=self.T2S_complex,
            T2S_frequency_shift=self.T2S_frequency_shift)
        perturbed_decay = np.concatenate(
            (perturbed_decay_t2, perturbed_decay_t2s))
        finite_diff = (perturbed_decay-decay) / \
            np.linalg.norm(finite_diff_step)
        weight = np.concatenate((
            self.T2_weight*np.ones(np.shape(perturbed_decay_t2)),
            np.ones(np.shape(perturbed_decay_t2s))))
        return finite_diff*weight

    def compute_derivative(
            self, model, finite_diff_step, T2_type, decay, centered=False):
        """ Compute derivative by finite difference."""
        perturbed_decay = self.mwf_analysis.compute_decay_curve(
            model+finite_diff_step, self.system_matrix[T2_type],
            T2_type, T2S_complex=self.T2S_complex,
            T2S_frequency_shift=self.T2S_frequency_shift)
        if centered:
            perturbed_decay_minus = self.mwf_analysis.compute_decay_curve(
                model-finite_diff_step, self.system_matrix[T2_type], T2_type,
                T2S_complex=self.T2S_complex)
            finite_diff = (perturbed_decay - perturbed_decay_minus) / \
                (2*np.linalg.norm(finite_diff_step))
        else:
            finite_diff = (perturbed_decay - decay) / \
                np.linalg.norm(finite_diff_step)
        return finite_diff

    def solve_bounded_lsq_problem(
            self, diff_decay, jacobian, jacobian_norm, model):

        jacobian_transpose = np.transpose(jacobian)
        JtJ_reg = np.matmul(jacobian_transpose, jacobian) + \
            self.hessian_damping*np.eye(self.n_model_parameters)

        b = -np.matmul(jacobian_transpose, diff_decay)

        bound_min, bound_max = self.compute_bounds(model, jacobian_norm)

        ls_inversion_output = lsq_linear(
            JtJ_reg, b, bounds=(bound_min, bound_max))
        model_update = np.divide(
            ls_inversion_output['x'].reshape((self.n_model_parameters, 1)),
            jacobian_norm.reshape((self.n_model_parameters, 1)))
        return model_update

    def compute_bounds(self, model, jacobian_norm):
        """Compute bounds to use in the least square solver."""
        bound_min = np.empty((self.n_model_parameters,))
        bound_max = np.empty((self.n_model_parameters,))
        for k in range(self.n_model_parameters):
            if abs(jacobian_norm[k]) < 1e-8:
                jacobian_norm[k] = 1e-8
            bound_min[k] = self.model_bounds[k][0] - model[k]
            bound_min[k] *= jacobian_norm[k]
            bound_max[k] = self.model_bounds[k][1] - model[k]
            bound_max[k] *= jacobian_norm[k]
        return bound_min, bound_max

    def save_niftii(self, param_dict):
        if param_dict['save_niftii'] == True:
            ngre = nib.load(os.path.join(param_dict['data_dir'],param_dict['KW_T2']))
            mwf = self.inverted_model[:, :, 5]
            mwf_nib = nib.Nifti1Image(mwf, ngre.affine)
            nib.save(mwf_nib, os.path.join(param_dict['data_dir'], 
                                  f'mwf_{self.signal_type}_slice{self.mwf_analysis.data.slice_num}.nii.gz'))

    def plot_results(self, param_dict, max_mwf=0.5):
        """
        plot MWF map and signal / fit in a single voxel
        """
        self.x = param_dict['voxel_to_plot'][0]
        self.y = param_dict['voxel_to_plot'][1]
        mwf = self.inverted_model[:, :, 5]
        mwf[mwf > max_mwf] = 0.0
        mwf = np.ma.masked_where(mwf == 0.0, mwf)
        
        if param_dict['plot_mwf_T2_T2s']:
            if  self.signal_type == 'joint':
                limits = self.set_subplot_limits('T2')
                maps = self.set_subplot_maps(mwf)
                titles = self.set_subplot_titles('T2', maps)
                self.make_subplots(maps, titles, limits)
                limits = self.set_subplot_limits('T2S')
                maps = self.set_subplot_maps(mwf,  T2S_joint=True)
                titles = self.set_subplot_titles('T2S', maps)
                self.make_subplots(maps, titles, limits)
            else:
                limits = self.set_subplot_limits(self.signal_type)
                maps = self.set_subplot_maps(mwf)
                titles = self.set_subplot_titles(self.signal_type, maps)
                self.make_subplots(maps, titles, limits)
                if param_dict['plot_voxel_curves']:
                    self.voxel_curves(self.x, self.y)
        if self.T2S_complex and param_dict['plot_freq']:
            self.plot_frequency_shift()
        if param_dict['plot_histo']:
            self.plot_mwf_histograms(mwf)
        plt.show()

    def set_subplot_limits(self, signal_type):
        """Set min and max values to display for each subplot."""
        if signal_type == 'T2S':
            limits = [(0.025, 0.25), (5, 15), (45, 65), (0, 0.005)]
        if signal_type == 'T2':
            limits = [(0.025, 0.25), (10, 25), (60, 90), (0, 0.005)]
        if self.T2_components == '3Diracs':
            limits.append((40, 90))
        else:
            limits.append((0, 3))
            limits.append((0, 3))
        return limits

    def set_subplot_maps(self, mwf, T2S_joint=False):
        self.final_cost = np.ma.masked_where(mwf == 0.0, self.final_cost)
        maps = [mwf]
        if self.T2_components == '3Diracs':
            maps.append(np.ma.masked_where(
                mwf == 0.0, self.inverted_model[:, :, 0]))
            maps.append(np.ma.masked_where(
                mwf == 0.0, self.inverted_model[:, :, 1]))
            maps.append(self.final_cost)
            maps.append(np.ma.masked_where(
                mwf == 0.0, self.inverted_model[:, :, 2]))
        elif T2S_joint:
            maps.append(np.ma.masked_where(
                mwf == 0.0, self.inverted_model[:, :, 6]))
            maps.append(np.ma.masked_where(
                mwf == 0.0, self.inverted_model[:, :, 8]))
            maps.append(self.final_cost)
            maps.append(np.ma.masked_where(
                mwf == 0.0, self.inverted_model[:, :, 7]))
            maps.append(np.ma.masked_where(
                mwf == 0.0, self.inverted_model[:, :, 9]))
        else:
            maps.append(np.ma.masked_where(
                mwf == 0.0, self.inverted_model[:, :, 0]))
            maps.append(np.ma.masked_where(
                mwf == 0.0, self.inverted_model[:, :, 2]))
            maps.append(self.final_cost)
            maps.append(np.ma.masked_where(
                mwf == 0.0, self.inverted_model[:, :, 1]))
            maps.append(np.ma.masked_where(
                mwf == 0.0, self.inverted_model[:, :, 3]))
        return maps

    def set_subplot_titles(self, signal_type, maps):
        """Set titles for each subplot."""
        titles = [f'MWF({self.x},{self.y}) = %5.2f' % maps[0][self.y, self.x]]
        titles.append(f'Fast {signal_type} = %5.2f' % maps[1][self.y, self.x])
        titles.append(f'Slow {signal_type} = %5.2f' % maps[2][self.y, self.x])
        titles.append('Residual norm  = %5.4f' % maps[3][self.y, self.y])
        if self.T2_components == '3Diracs':
            titles.append('3rd T2S = %5.2f' % maps[4][self.y, self.x])
        else:
            titles.append(f'Fast {signal_type} dev. = %5.2f' %
                          maps[4][self.y, self.x])
            titles.append(f'Slow {signal_type} dev. = %5.2f' %
                          maps[5][self.y, self.x])
        return titles

    def make_subplots(self, maps, titles, limits):
        """Make a 2*3 figure with following data:
        maps: list of the 2D arrays to plot,
        titles: list of subplot titles,
        limits: list of subplot displayed value limits. """
        cmap = plt.cm.get_cmap('viridis')
        cmap.set_bad(color='black')
        fig, ax = plt.subplots(2, 3, figsize=(12, 6))
        for index in range(len(titles)):
            im = ax.flat[index].imshow(
                maps[index], cmap=cmap,
                vmin=limits[index][0], vmax=limits[index][1])
            ax.flat[index].axis('off')
            ax.flat[index].set_facecolor('b')
            ax.flat[index].set_title(titles[index])
            ax.flat[index].scatter(self.x, self.y, s=5, c='red', marker='o')
            fig.colorbar(im, ax=ax.flat[index])
        fig.set_facecolor('w')
        text = f"{self.n_iters} iterations, Initial: {self.initial_model}\n, " + \
            f"Regul: {self.regularization}"
        fig.suptitle(text, va='bottom')

    def plot_frequency_shift(self):
        """Plot the frequency shift inverted parameter over all slice voxels."""
        if self.signal_type == 'T2S':
            index_param1, index_param2, index_param3 = 6, 7, 8
        elif self.signal_type == 'joint':
            index_param1, index_param2, index_param3 = 11, 12, 13
        fig, ax = plt.subplots(1, 3, figsize=(12, 3))
        im = ax[0].imshow(-self.inverted_model[:, :, index_param1],
                          cmap='viridis', vmin=-25, vmax=25)
        ax[0].set_title('Fast frequency shift')
        fig.colorbar(im, ax=ax[0])
        ax[0].axis('off')
        im = ax[1].imshow(-self.inverted_model[:, :, index_param2],
                          cmap='viridis', vmin=-25, vmax=25)
        ax[1].set_title('Slow frequency shift')
        fig.colorbar(im, ax=ax[1])
        ax[1].axis('off')
        im = ax[2].imshow(-self.inverted_model[:, :, index_param3]%(2*np.pi),
                          cmap='viridis')
        ax[2].set_title('Initial phase term')
        fig.colorbar(im, ax=ax[2])
        ax[2].axis('off')

    def voxel_curves(self, x, y, save_covariance=False):
        model = self.inverted_model[y, x, :]
        signal, fit, full_distribution = self.compute_model_curves(
            y, x, self.signal_type, model)
        if save_covariance:
            self.save_voxel_covariance(y, x, model, fit)
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12, 3))
        ax1.plot(
            self.mwf_analysis.tsig[self.signal_type],
            signal, 'o-', label='signal')
        ax1.plot(
            self.mwf_analysis.tsig[self.signal_type],
            fit[:self.mwf_analysis.sig_n_pts[self.signal_type]],
            '-', label='fit')
        ax1.set_xlabel('%s [ms]' % self.mwf_analysis.tvnm[self.signal_type])
        ax1.set_title('%s signal (norm.)' % (self.signal_type))
        ax1.legend()
        if hasattr(self.mwf_analysis, 'synthetic'):
            ax2.plot(
                self.mwf_analysis.tmod[self.signal_type],
                self.mwf_analysis.dist[self.signal_type], label='true')
        ax2.plot(self.mwf_analysis.tmod[self.signal_type],
                 full_distribution, label='inverted')
        ax2.set_xlabel('%s [ms]' % (self.signal_type))
        ax2.set_title('MWF = %4.2f' % (model[5]))
        ax2.legend()
        if self.T2S_complex:
            phase = self.observed_data['CT2S'][y, x, :]
            ax3.plot(
                self.mwf_analysis.tsig['T2S'], phase, 'o-', label='phase')
            ax3.plot(
                self.mwf_analysis.tsig['T2S'],
                fit[self.mwf_analysis.sig_n_pts['T2S']:], '-', label='fit')
            ax3.set_xlabel('T2S [ms]')
            ax3.set_title('T2S phase')
            ax3.legend()
        elif self.T2S_frequency_shift:
            im = ax3.imshow(self.inverted_model[:, :, 6],
                              cmap='viridis', vmin=-15, vmax=15)
            ax3.set_title('Fast frequency shift')
            fig.colorbar(im, ax=ax3)
            ax3.axis('off')

    def compute_model_curves(self, x, y, signal_type, model):
        signal = self.normalize_obs_decay(signal_type, x, y)
        if signal_type == "T2":
            n_fs = np.argmin(
                np.abs(self.mwf_analysis.b1_grid -
                       self.mwf_analysis.data.slice['B1'][
                           self.down_sampling*x, self.down_sampling*y]))
            self.system_matrix['T2'] = self.mwf_analysis.sm['T2'][:, :, n_fs]
        fit, full_distribution = self.mwf_analysis.compute_decay_curve(
            model, self.system_matrix[signal_type], signal_type,
            model_component=self.T2_components,
            T2S_complex=self.T2S_complex, return_distribution=True)
        return signal, fit, full_distribution

    def save_voxel_covariance(self, x, y, model, fit):
        jacobian = self.compute_jacobian(
            fit, model.reshape((self.n_model_parameters, 1)),
            normalize_jac=False)
        covariance_matrix = self.compute_covariance(jacobian)
        std_dev = np.sqrt(np.diag(covariance_matrix))
        file_name = f"Covariance_{self.signal_type}"
        np.savetxt(os.path.join(self.working_dir, file_name),
                   covariance_matrix, fmt='%4.2f')

    def compute_covariance(self, jacobian, normalization=True):
        """Compute the covariance associated to the jacobian matrix."""
        damping = self.hessian_damping*np.eye(self.n_model_parameters)
        if not normalization:
            column_norm = np.linalg.norm(jacobian, axis=0)
            damping /= (column_norm@column_norm.T)
        else:
            jacobian = normalize(jacobian, axis=0, norm='l2')
        jacobian_transpose = np.transpose(jacobian)
        JtJ = np.matmul(jacobian_transpose, jacobian) + damping
        covariance_matrix = np.linalg.inv(JtJ)
        return covariance_matrix

    def plot_mwf_histograms(self, mwf):
        """Compute mwf histogram over pixels"""
        plt.figure()
        bins = np.linspace(0.05, 0.3, 25)
        plt.hist(mwf.flatten(), bins=bins)
        plt.xlabel('MWF')
        plt.ylabel('Count')
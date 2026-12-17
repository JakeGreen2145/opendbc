import numpy as np

from opendbc.can import CANPacker
from opendbc.car import Bus, DT_CTRL, rate_limit, make_tester_present_msg, structs
from opendbc.car.honda import hondacan
from opendbc.car.honda.values import CAR, CruiseButtons, HondaFlags, CarControllerParams
from opendbc.car.interfaces import CarControllerBase

from opendbc.sunnypilot.car.honda.mads import MadsCarController
from opendbc.sunnypilot.car.honda.gas_interceptor import GasInterceptorCarController
from opendbc.sunnypilot.car.honda.icbm import IntelligentCruiseButtonManagementInterface
from opendbc.sunnypilot.car.honda.eps_mod import EpsModCarController

VisualAlert = structs.CarControl.HUDControl.VisualAlert
LongCtrlState = structs.CarControl.Actuators.LongControlState


def compute_gb_honda_bosch(accel, speed):
  # TODO returns 0s, is unused
  return 0.0, 0.0


def compute_gb_honda_nidec(accel, speed, brake_scale=4.8, creep_brake_value=0.15):
  creep_brake = 0.0
  creep_speed = 2.3
  if speed < creep_speed:
    creep_brake = (creep_speed - speed) / creep_speed * creep_brake_value
  gas_gb = float(accel) / 4.8 - creep_brake
  brake_gb = float(accel) / brake_scale - creep_brake
  return np.clip(gas_gb, 0.0, 1.0), np.clip(-brake_gb, 0.0, 1.0)


def compute_gas_brake(accel, speed, CP):
  if CP.flags & HondaFlags.BOSCH:
    return compute_gb_honda_bosch(accel, speed)
  elif CP.carFingerprint == CAR.HONDA_ACCORD_9G:
    # Lower creep_brake_value (0.05 vs 0.15) so standstill departures release brakes at
    # accel > +0.21 m/s^2 and command PCM gas > +0.24 m/s^2 instead of stalling until +0.72 m/s^2.
    return compute_gb_honda_nidec(accel, speed, brake_scale=4.2, creep_brake_value=0.05)
  else:
    return compute_gb_honda_nidec(accel, speed)


# TODO not clear this does anything useful
def actuator_hysteresis(brake, braking, brake_steady):
  # hyst params
  brake_hyst_on = 0.02    # to activate brakes exceed this value
  brake_hyst_off = 0.005  # to deactivate brakes below this value
  brake_hyst_gap = 0.01   # don't change brake command for small oscillations within this value

  # *** hysteresis logic to avoid brake blinking. go above 0.1 to trigger
  if (brake < brake_hyst_on and not braking) or brake < brake_hyst_off:
    brake = 0.
  braking = brake > 0.

  # for small brake oscillations within brake_hyst_gap, don't change the brake command
  if brake == 0.:
    brake_steady = 0.
  elif brake > brake_steady + brake_hyst_gap:
    brake_steady = brake - brake_hyst_gap
  elif brake < brake_steady - brake_hyst_gap:
    brake_steady = brake + brake_hyst_gap
  brake = brake_steady

  return brake, braking, brake_steady


def brake_pump_hysteresis(apply_brake, apply_brake_last, last_pump_ts, ts):
  pump_on = False

  # reset pump timer if:
  # - there is an increment in brake request
  # - we are applying steady state brakes and we haven't been running the pump
  #   for more than 20s (to prevent pressure bleeding)
  if apply_brake > apply_brake_last or (ts - last_pump_ts > 20. and apply_brake > 0):
    last_pump_ts = ts

  # once the pump is on, run it for at least 0.2s
  if ts - last_pump_ts < 0.2 and apply_brake > 0:
    pump_on = True

  return pump_on, last_pump_ts


def process_hud_alert(hud_alert):
  alert_fcw = False
  alert_steer_required = False

  # Make sure FCW is prioritized over steering required
  # TODO: implement separate available LDW alert
  if hud_alert == VisualAlert.fcw:
    alert_fcw = True
  elif hud_alert in (VisualAlert.steerRequired, VisualAlert.ldw):
    alert_steer_required = True

  return alert_fcw, alert_steer_required


class CarController(CarControllerBase, MadsCarController, GasInterceptorCarController, IntelligentCruiseButtonManagementInterface,
                    EpsModCarController):
  def __init__(self, dbc_names, CP, CP_SP):
    CarControllerBase.__init__(self, dbc_names, CP, CP_SP)
    MadsCarController.__init__(self)
    GasInterceptorCarController.__init__(self, CP, CP_SP)
    IntelligentCruiseButtonManagementInterface.__init__(self, CP, CP_SP)
    EpsModCarController.__init__(self, CP, CP_SP)
    self.packer = CANPacker(dbc_names[Bus.pt])
    self.params = CarControllerParams(CP)
    self.CAN = hondacan.CanBus(CP)
    self.tja_control = bool(CP.flags & HondaFlags.BOSCH_TJA_CONTROL)

    self.braking = False
    self.brake_steady = 0.
    self.brake_last = 0.
    self.apply_brake_last = 0
    self.last_pump_ts = 0.
    self.stopping_counter = 0

    self.accel = 0.0
    self.speed = 0.0
    self.gas = 0.0
    self.brake = 0.0
    self.last_torque = 0.0
    self.last_angle = 0.0
    self.angle_trim = 0.0
    self.was_moving = False
    self.standstill_reset_frames = 0
    self.angle_l210 = bool(CP.flags & HondaFlags.NIDEC_ANGLE_L210)
    self.brake_max = self.params.NIDEC_ACCORD_9G_BRAKE_MAX if CP.carFingerprint == CAR.HONDA_ACCORD_9G else self.params.NIDEC_BRAKE_MAX
    self.e4_counter = 0

  def update(self, CC, CC_SP, CS, now_nanos):
    MadsCarController.update_mads(self, self.CP, CC, CC_SP)
    actuators = CC.actuators
    hud_control = CC.hudControl
    hud_v_cruise = hud_control.setSpeed / CS.v_cruise_factor if hud_control.speedVisible else 255
    pcm_cancel_cmd = CC.cruiseControl.cancel

    if CC.longActive:
      accel = actuators.accel
      gas, brake = compute_gas_brake(actuators.accel, CS.out.vEgo, self.CP)
    else:
      accel = 0.0
      gas, brake = 0.0, 0.0

    # *** rate limit steer ***
    limited_torque = rate_limit(actuators.torque, self.last_torque, -self.params.STEER_DELTA_DOWN * DT_CTRL,
                                self.params.STEER_DELTA_UP * DT_CTRL)
    self.last_torque = limited_torque

    # *** apply brake hysteresis ***
    pre_limit_brake, self.braking, self.brake_steady = actuator_hysteresis(brake, self.braking, self.brake_steady)

    # On Accord 9G (brake_max=512), cap standstill stopping hold (~163/512 cb) so it holds
    # firmly without over-clamping hydraulic pressure before stop-and-go departures.
    if self.CP.carFingerprint == CAR.HONDA_ACCORD_9G:
      if actuators.longControlState == LongCtrlState.stopping and CS.out.vEgo < 0.3:
        pre_limit_brake = min(pre_limit_brake, 0.32)

    # *** rate limit after the enable check ***
    self.brake_last = rate_limit(pre_limit_brake, self.brake_last, -2., DT_CTRL)

    # vehicle hud display, wait for one update from 10Hz 0x304 msg
    alert_fcw, alert_steer_required = process_hud_alert(hud_control.visualAlert)

    # **** process the car messages ****

    # steer torque is converted back to CAN reference (positive when steering right)
    apply_torque = int(np.clip(-limited_torque, -1.0, 1.0) * self.params.STEER_MAX)
    if self.eps_mod_lookup is not None:
      apply_torque = EpsModCarController.get_apply_torque(self, limited_torque)

    # Send CAN commands
    can_sends = []

    # tester present - w/ no response (keeps radar disabled)
    if self.CP.flags & HondaFlags.BOSCH and not (self.CP.flags & HondaFlags.BOSCH_RADARLESS) and self.CP.openpilotLongitudinalControl:
      if self.frame % 10 == 0:
        can_sends.append(make_tester_present_msg(0x18DAB0F1, 1, suppress_response=True))

    # Send steering command.
    if self.angle_l210:
      # 3-frame (30 ms) 0x0D pulse when coming to a stop: zeroes 15bD's residual integrator (eliminates
      # standstill dry-tire jitter) while keeping STOCK_LKAS_GAIN ~98% ready for stop-sign launches.
      if CS.out.vEgo > 0.3:
        self.was_moving = True
        self.standstill_reset_frames = 0
      elif CS.out.vEgo < 0.15 and self.was_moving:
        self.was_moving = False
        self.standstill_reset_frames = 3
      standstill_pulse = self.standstill_reset_frames > 0
      if standstill_pulse:
        self.standstill_reset_frames -= 1

      # Auto-recover if EPS soft-rebooted back to ACTIVE_MODE==0: 15bD requires ~630 ms
      # of 0x0D standby to re-latch Angle Mode (mod=1), otherwise MADS 0x4C deadlocks in rsn=2.
      # Also hold 0x0D standby while 0x6A2 REF_LATCHED==0 (post-boot/reboot resolver-to-SAS
      # calibration not yet latched) so we never spam 0x4C into a 15-20 Hz rsn=6 fault loop.
      eff_lat_active = (
        bool(CC.latActive)
        and CS.eps_angle_cal_ready
        and not (CS.eps_cal_seen and CS.eps_active_mode == 0)
        and not standstill_pulse
      )
      act_angle = float(CS.out.steeringAngleDeg)
      # At standstill (vEgo < 0.3 m/s), track 0x6A2 LINEAR_ANGLE (w0) rather than 0x156 SAS so
      # dry-tire torsion-bar twist (1-2 deg between SAS and motor-side w0) never drives a positive-
      # feedback oscillation in 15bD's inner angle loop (Drive 10 SS #6).
      standstill_angle = (
        CS.eps_linear_angle
        if (CS.eps_angle_cal_ready and CS.eps_linear_angle is not None)
        else act_angle
      )
      if eff_lat_active:
        # Snap last_angle immediately when EPS angle loop is disarmed OR in confirmed driver override
        # (ANGLE_OUT==0 while steeringPressed: FUN_00037602 resets the rate-fault counter so zero rsn=4).
        # Never snap on a 1-frame steeringPressed buzz blip while ANGLE_OUT != 0.
        eps_override = CS.eps_cal_seen and CS.eps_angle_out == 0 and CS.out.steeringPressed
        if (CS.eps_cal_seen and not CS.eps_angle_armed) or eps_override:
          self.angle_trim = 0.0
          self.last_angle = standstill_angle if CS.out.vEgo < 0.3 else act_angle
        else:
          # Match 15bD's 0x37934 slew (167 deg/s <=8 m/s) while staying well below 0x377C4 fault limits
          # (352/220/88 deg/s @ 5/10/15 m/s) so turns and post-turn unwinds never lag behind.
          max_step = float(np.interp(CS.out.vEgo, [5.0, 10.0, 15.0], [2.2, 1.0, 0.45]))
          if CS.out.vEgo < 0.3:
            self.angle_trim = 0.0
            target_angle = standstill_angle
          elif CS.out.steeringPressed:
            # Smoothly track actual steering angle during light driver touch without tripping rsn=4
            self.angle_trim = 0.0
            target_angle = act_angle
          else:
            # Gentle, bounded outer-loop integral trim (vEgo > 12 m/s, hands-off) to eliminate
            # steady-state EPS P-droop in highway curves without exciting low-speed column resonance.
            if CS.out.vEgo > 12.0:
              err = actuators.steeringAngleDeg - act_angle
              if abs(err) > 0.8:
                self.angle_trim = float(np.clip(self.angle_trim + 0.4 * err * DT_CTRL, -5.0, 5.0))
              if abs(actuators.steeringAngleDeg) < 2.0:
                self.angle_trim *= 0.995
            else:
              self.angle_trim *= 0.95
            # Allow +-50 deg lead at low speed (full 6a4_out authority into tight turns), tapering to +-20 deg >=10 m/s
            max_lead = float(np.interp(CS.out.vEgo, [5.0, 10.0], [50.0, 20.0]))
            target_angle = float(np.clip(actuators.steeringAngleDeg + self.angle_trim, act_angle - max_lead, act_angle + max_lead))
          self.last_angle = float(rate_limit(target_angle, self.last_angle, -max_step, max_step))
      else:
        self.angle_trim = 0.0
        self.last_angle = standstill_angle if CS.out.vEgo < 0.3 else act_angle
      # 100 Hz 0xE4 byte-3 schedule:
      # - frame % 10 == 8 (10 Hz): 0xBA -> latch 0x6A5 telemetry Mode 10 (R8C 5ad7/5ad8/5adb, P6.4, iq, tx_bias)
      # - frame % 10 == 3 (10 Hz): 0xD2 when moving & active (UARTA0 Mode-1 tx_5aa4 bias iq>>1 within +-0x1000,
      #   refreshes 300 ms R8C_BIAS_FRESH), or 0xD0 when stopped/inactive (clears bias immediately)
      # - remaining 80 Hz: 0xC1 (Lever A) when moving & active, else 0x00
      if self.frame % 10 == 8:
        boost_d3 = 0xBA
      elif self.frame % 10 == 3:
        boost_d3 = 0xD2 if (eff_lat_active and CS.out.vEgo >= 0.3) else 0xD0
      elif eff_lat_active and CS.out.vEgo >= 0.3:
        boost_d3 = 0xC1
      else:
        boost_d3 = 0x00
      can_sends.append(hondacan.create_l210_angle_control(self.CAN.lkas, self.last_angle, eff_lat_active, self.e4_counter, boost_d3=boost_d3))
      self.e4_counter = (self.e4_counter + 1) & 3
    else:
      can_sends.append(hondacan.create_steering_control(self.packer, self.CAN, apply_torque, CC.latActive, self.tja_control))

    # wind brake from air resistance decel at high speed
    wind_brake = np.interp(CS.out.vEgo, [0.0, 2.3, 35.0], [0.001, 0.002, 0.15])
    # all of this is only relevant for HONDA NIDEC
    max_accel_v = (self.params.NIDEC_ACCORD_9G_MAX_ACCEL_V
                   if self.CP.carFingerprint == CAR.HONDA_ACCORD_9G
                   else self.params.NIDEC_MAX_ACCEL_V)
    max_accel = np.interp(CS.out.vEgo, self.params.NIDEC_MAX_ACCEL_BP, max_accel_v)
    # TODO this 1.44 is just to maintain previous behavior
    pcm_speed_BP = [-wind_brake,
                    -wind_brake * (3 / 4),
                    0.0,
                    0.5]
    # The Honda ODYSSEY seems to have different PCM_ACCEL
    # msgs, is it other cars too?
    if self.CP_SP.enableGasInterceptor or not CC.longActive:
      pcm_speed = 0.0
      pcm_accel = int(0.0)
    elif self.CP.flags & HondaFlags.NIDEC_ALT_PCM_ACCEL:
      pcm_speed_V = [0.0,
                     np.clip(CS.out.vEgo - 3.0, 0.0, 100.0),
                     np.clip(CS.out.vEgo + 0.0, 0.0, 100.0),
                     np.clip(CS.out.vEgo + 5.0, 0.0, 100.0)]
      pcm_speed = float(np.interp(gas - brake, pcm_speed_BP, pcm_speed_V))
      pcm_accel = int(1.0 * self.params.NIDEC_GAS_MAX)
    else:
      pcm_speed_V = [0.0,
                     np.clip(CS.out.vEgo - 2.0, 0.0, 100.0),
                     np.clip(CS.out.vEgo + 2.0, 0.0, 100.0),
                     np.clip(CS.out.vEgo + 5.0, 0.0, 100.0)]
      pcm_speed = float(np.interp(gas - brake, pcm_speed_BP, pcm_speed_V))
      accel_div = 1.0 if self.CP.carFingerprint == CAR.HONDA_ACCORD_9G else 1.44
      pcm_accel = int(np.clip((accel / accel_div) / max_accel, 0.0, 1.0) * self.params.NIDEC_GAS_MAX)
      if (self.CP.flags & HondaFlags.NIDEC_CAMERALESS) and (gas <= 0.0 or self.brake_last > 0.0):
        pcm_accel = 0
        pcm_speed = 0.0

    if not self.CP.openpilotLongitudinalControl:
      if self.frame % 2 == 0 and not (self.CP.flags & (HondaFlags.BOSCH_RADARLESS | HondaFlags.BOSCH_CANFD)):
        can_sends.append(hondacan.create_bosch_supplemental_1(self.packer, self.CAN))
      # If using stock ACC, spam cancel command to kill gas when OP disengages.
      if pcm_cancel_cmd:
        can_sends.append(hondacan.spam_buttons_command(self.packer, self.CAN, CruiseButtons.CANCEL, self.CP))
      elif CC.cruiseControl.resume:
        can_sends.append(hondacan.spam_buttons_command(self.packer, self.CAN, CruiseButtons.RES_ACCEL, self.CP))

    else:
      # Send gas and brake commands.
      if self.frame % 2 == 0:
        ts = self.frame * DT_CTRL

        if self.CP.flags & HondaFlags.BOSCH:
          self.accel = float(np.clip(accel, self.params.BOSCH_ACCEL_MIN, self.params.BOSCH_ACCEL_MAX))
          self.gas = float(np.interp(accel, self.params.BOSCH_GAS_LOOKUP_BP, self.params.BOSCH_GAS_LOOKUP_V))

          stopping = actuators.longControlState == LongCtrlState.stopping
          self.stopping_counter = self.stopping_counter + 1 if stopping else 0
          can_sends.extend(hondacan.create_acc_commands(self.packer, self.CAN, CC.enabled, CC.longActive, self.accel, self.gas,
                                                        self.stopping_counter, self.CP))
        else:
          apply_brake = np.clip(self.brake_last - wind_brake, 0.0, 1.0)
          apply_brake = int(np.clip(apply_brake * self.brake_max, 0, self.brake_max - 1))
          pump_on, self.last_pump_ts = brake_pump_hysteresis(apply_brake, self.apply_brake_last, self.last_pump_ts, ts)

          pcm_override = True
          can_sends.append(hondacan.create_brake_command(self.packer, self.CAN, apply_brake, pump_on,
                                                         pcm_override, pcm_cancel_cmd, alert_fcw,
                                                         CS.stock_brake, self.CP_SP))
          self.apply_brake_last = apply_brake
          self.brake = apply_brake / self.brake_max

          can_sends.extend(GasInterceptorCarController.update_gas_interceptor(self, CC, CS, gas, brake, wind_brake, self.packer, self.frame))

    # Send dashboard UI commands.
    if self.frame % 10 == 0:
      if self.CP.openpilotLongitudinalControl:
        # On Nidec, this also controls longitudinal positive acceleration
        can_sends.append(hondacan.create_acc_hud(self.packer, self.CAN.pt, self.CP, CC.enabled, pcm_speed, pcm_accel,
                                                 hud_control, hud_v_cruise, CS.is_metric, CS.acc_hud))

      steering_available = CS.out.cruiseState.available and (
        self.angle_l210 or CS.out.vEgo > max(self.params.STEER_GLOBAL_MIN_SPEED, self.CP.minSteerSpeed)
      )
      can_sends.extend(hondacan.create_lkas_hud(self.packer, self.CAN.lkas, self.CP, hud_control, CC.latActive,
                                                steering_available, alert_steer_required, CS.lkas_hud, self.dashed_lanes))

      if self.CP.openpilotLongitudinalControl:
        # TODO: combining with create_acc_hud block above will change message order and will need replay logs regenerated
        if self.CP.flags & HondaFlags.BOSCH and not (self.CP.flags & HondaFlags.BOSCH_RADARLESS):
          can_sends.append(hondacan.create_radar_hud(self.packer, self.CAN.pt))
        if self.CP.carFingerprint == CAR.HONDA_CIVIC_BOSCH:
          can_sends.append(hondacan.create_legacy_brake_command(self.packer, self.CAN.pt))
        if not (self.CP.flags & HondaFlags.BOSCH):
          self.speed = pcm_speed
          if not self.CP_SP.enableGasInterceptor:
            self.gas = pcm_accel / self.params.NIDEC_GAS_MAX

    # Intelligent Cruise Button Management
    can_sends.extend(IntelligentCruiseButtonManagementInterface.update_icbm(self, CC_SP, self.packer, self.frame,
                                                                       self.last_button_frame, self.CAN))

    new_actuators = actuators.as_builder()
    new_actuators.speed = self.speed
    new_actuators.accel = self.accel
    new_actuators.gas = self.gas
    new_actuators.brake = self.brake
    new_actuators.torque = self.last_torque
    new_actuators.torqueOutputCan = apply_torque
    if self.angle_l210:
      new_actuators.steeringAngleDeg = self.last_angle

    self.frame += 1
    return new_actuators, can_sends

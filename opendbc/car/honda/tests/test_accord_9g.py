import unittest

from opendbc.can import CANPacker
from opendbc.car import Bus, gen_empty_fingerprint, structs
from opendbc.car.fw_versions import match_fw_to_car
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.values import CAR, DBC, STEER_THRESHOLD, HondaFlags, HondaSafetyFlags


class TestAccord9G(unittest.TestCase):
  def test_requires_custom_pcm(self):
    fw = structs.CarParams.CarFw
    for vsa in (b'57114-T2G-A040', b'57114+T2G+A040'):
      other = [fw(brand='honda', ecu='eps', address=0x18da30f1, fwVersion=b'39990-T2G-L210\x00\x00'),
               fw(brand='honda', ecu='vsa', address=0x18da28f1, fwVersion=vsa + b'\x00\x00')]
      pcm = fw(brand='honda', ecu='engine', address=0x18da0ef1, fwVersion=b'37805-5G0-A58A\x00\x00')
      self.assertEqual(match_fw_to_car([pcm, *other], '', log=False), (True, {CAR.HONDA_ACCORD_9G}))
      pcm.fwVersion = b'37805-5G0-A570\x00\x00'
      for partial in (other, [pcm, *other]):
        self.assertNotIn(CAR.HONDA_ACCORD_9G, match_fw_to_car(partial, '', log=False)[1])

  def setUp(self):
    c = CAR.HONDA_ACCORD_9G
    fp = gen_empty_fingerprint()
    fp[0][0x188] = 6
    cp = CarInterface.get_params(c, fp, [], False, False, False)
    cp_sp = CarInterface.get_params_sp(cp, c, fp, [], False, False, False)
    self.ci = CarInterface(cp, cp_sp)
    self.packer = CANPacker(DBC[c][Bus.pt])

  def test_single_bus(self):
    self.assertEqual(set(self.ci.can_parsers), {Bus.pt})
    self.assertEqual(self.ci.CP.steerControlType, structs.CarParams.SteerControlType.angle)
    self.assertEqual(self.ci.CP.safetyConfigs[0].safetyParam, HondaSafetyFlags.NIDEC_ALT | HondaSafetyFlags.NIDEC_CAMERALESS_ANGLE)
    self.assertFalse(self.ci.CP.flags & HondaFlags.HYBRID)
    self.assertFalse(self.ci.CP_SP.enableGasInterceptor)
    self.ci.update([])  # Register the signals read by CarState before delivering frames.
    # Single-frame transient ANGLE_FAULT is debounced; 3+ consecutive frames raise steerFaultTemporary
    for i, (fault, expect) in enumerate(((False, False), (True, False), (True, False), (True, True), (False, False)), 1):
      msgs = [self.packer.make_can_msg('GEARBOX_AUTO', 0, {'GEAR_SHIFTER': 8}),
              self.packer.make_can_msg('EPS_CAL_STATUS', 0, {'ANGLE_FAULT': fault}),
              self.packer.make_can_msg('SCM_FEEDBACK', 0, {'LEFT_BLINKER': 1})]
      cs, _ = self.ci.update([(i * 20_000_000, msgs)])
      self.assertEqual(cs.gearShifter, structs.CarState.GearShifter.drive)
      self.assertEqual(cs.steerFaultTemporary, expect)
      self.assertTrue(cs.leftBlinker)

  def test_braking_and_steering(self):
    self.ci.update([])
    self.ci.CS.out.vEgo = 10.
    cc = structs.CarControl(enabled=True, latActive=True, longActive=True)
    cc.actuators.steeringAngleDeg = 12.
    cc.actuators.accel = -2.
    for i in range(11):
      actuators, sends = self.ci.apply(cc.as_reader(), structs.CarControlSP(), i * 10_000_000)
    self.assertTrue(all(bus == 0 for _, _, bus in sends))
    frames = {addr: data for addr, data, _ in sends}
    self.assertEqual(set(frames), {0xE4, 0x1FA, 0x30C, 0x33D})
    self.assertGreater(actuators.brake, 0.)
    self.assertEqual(frames[0x30C][:3], bytes(3))  # PCM speed and gas
    self.assertGreater(actuators.steeringAngleDeg, 0.)
    self.assertLess(actuators.steeringAngleDeg, cc.actuators.steeringAngleDeg)
    # Lever A (0xC1) active at all moving speeds (>= 0.3 m/s)
    self.assertEqual(frames[0xE4][2:4], b'\x4c\xc1')
    # At low speed (2 m/s), lead is bounded to +-50 deg and Lever A stays ON (0xC1)
    self.ci.CS.out.vEgo = 2.0
    self.ci.CS.out.steeringAngleDeg = -20.0
    self.ci.CS.eps_cal_seen = True
    self.ci.CS.eps_active_mode = 1
    self.ci.CS.eps_angle_armed = True
    self.ci.CS.eps_angle_out = 10000
    cc.actuators.steeringAngleDeg = -110.0
    for i in range(40):
      actuators, sends = self.ci.apply(cc.as_reader(), structs.CarControlSP(), (12 + i) * 10_000_000)
    self.assertEqual(next(data for addr, data, _ in sends if addr == 0xE4)[2:4], b'\x4c\xc1')
    self.assertAlmostEqual(actuators.steeringAngleDeg, -70.0, places=2)
    # Single-frame steeringPressed spike while ANGLE_OUT != 0 must rate-limit smoothly (<= 2.2 deg, no rsn=4)
    prev_ang = actuators.steeringAngleDeg
    self.ci.CS.out.steeringPressed = True
    actuators, _ = self.ci.apply(cc.as_reader(), structs.CarControlSP(), 530_000_000)
    self.assertLessEqual(abs(actuators.steeringAngleDeg - prev_ang), 2.25)
    # Confirmed EPS driver override (ANGLE_OUT == 0 while steeringPressed) snaps immediately to actual angle
    self.ci.CS.eps_angle_out = 0
    self.ci.CS.out.steeringAngleDeg = 5.0
    actuators, _ = self.ci.apply(cc.as_reader(), structs.CarControlSP(), 540_000_000)
    self.assertAlmostEqual(actuators.steeringAngleDeg, 5.0, places=2)
    self.ci.CS.out.steeringPressed = False
    self.ci.CS.eps_angle_out = 5000
    # Coming to a stop (<0.15 m/s) triggers a 3-frame 0x0D integrator-reset pulse, then returns to 0x4C
    self.ci.CS.out.vEgo = 0.0
    for j in range(3):
      _, sends = self.ci.apply(cc.as_reader(), structs.CarControlSP(), (55 + j) * 10_000_000)
      e4 = next(data for addr, data, _ in sends if addr == 0xE4)
      self.assertEqual(e4[:3], b'\x00\x00\x0d')
      self.assertIn(e4[3], (0x00, 0xD0, 0xBA))
    _, sends = self.ci.apply(cc.as_reader(), structs.CarControlSP(), 580_000_000)
    self.assertEqual(next(data for addr, data, _ in sends if addr == 0xE4)[2:4], b'\x4c\x00')
    # If EPS soft-reboots to ACTIVE_MODE==0, controller sends 0x0D standby to auto-recover
    self.ci.CS.out.vEgo = 5.0
    self.ci.CS.eps_active_mode = 0
    _, sends = self.ci.apply(cc.as_reader(), structs.CarControlSP(), 590_000_000)
    self.assertEqual(next(data for addr, data, _ in sends if addr == 0xE4)[:3], b'\x00\x00\x0d')
    self.ci.CS.eps_active_mode = 1
    self.ci.CS.eps_angle_armed = True
    _, sends = self.ci.apply(structs.CarControl().as_reader(), structs.CarControlSP(), 600_000_000)
    self.assertEqual(next(data for addr, data, _ in sends if addr == 0xE4)[:3], b'\x00\x00\x0d')

  def test_steer_threshold_and_override_snap(self):
    self.assertEqual(STEER_THRESHOLD[CAR.HONDA_ACCORD_9G], 2200)
    self.ci.update([])
    # V6 hands-off recoil (up to ~2000-2100) must not trigger steeringPressed
    for idx, (trq, expect_pressed) in enumerate(((2000, False), (-2100, False), (2200, False), (2201, True), (-2500, True)), 1):
      msgs = [self.packer.make_can_msg('STEER_STATUS', 0, {'STEER_TORQUE_SENSOR': trq})]
      cs, _ = self.ci.update([(idx * 10_000_000, msgs)])
      self.assertEqual(cs.steeringPressed, expect_pressed, f"trq={trq}")
    # Hands-off mid-turn at 2000 torque must keep advancing 0xE4 toward target (no self-collapse)
    msgs = [
      self.packer.make_can_msg('STEER_STATUS', 0, {'STEER_TORQUE_SENSOR': 2000}),
      self.packer.make_can_msg('STEERING_SENSORS', 0, {'STEER_ANGLE': -20.0}),
      self.packer.make_can_msg('EPS_CAL_STATUS', 0, {'BUILD_ID': 0x15, 'ACTIVE_MODE': 1, 'ANGLE_STEERING': 1, 'ANGLE_OUT': 15000}),
    ]
    self.ci.update([(60_000_000, msgs)])
    self.ci.CS.out.vEgo = 3.0
    self.ci.CC.last_angle = -40.0
    cc = structs.CarControl(enabled=True, latActive=True)
    cc.actuators.steeringAngleDeg = -80.0
    actuators, sends = self.ci.apply(cc.as_reader(), structs.CarControlSP(), 60_000_000)
    self.assertLess(actuators.steeringAngleDeg, -41.0)
    self.assertEqual(next(data for addr, data, _ in sends if addr == 0xE4)[2:4], b'\x4c\xc1')
    # Real driver takeover (>2200) with confirmed EPS override (ANGLE_OUT == 0) snaps cleanly to act_angle
    msgs = [
      self.packer.make_can_msg('STEER_STATUS', 0, {'STEER_TORQUE_SENSOR': -2600}),
      self.packer.make_can_msg('STEERING_SENSORS', 0, {'STEER_ANGLE': 12.5}),
      self.packer.make_can_msg('EPS_CAL_STATUS', 0, {'BUILD_ID': 0x15, 'ACTIVE_MODE': 1, 'ANGLE_STEERING': 1, 'ANGLE_OUT': 0}),
    ]
    self.ci.update([(70_000_000, msgs)])
    self.ci.CS.out.vEgo = 3.0
    actuators, _ = self.ci.apply(cc.as_reader(), structs.CarControlSP(), 70_000_000)
    self.assertTrue(self.ci.CS.out.steeringPressed)
    self.assertAlmostEqual(actuators.steeringAngleDeg, 12.5, places=2)

  def test_eps_linear_angle_cal_ready_gate(self):
    self.ci.update([])
    # Default True when 0x6A2 has not been observed (synthetic/mocked bus compatibility)
    self.assertTrue(self.ci.CS.eps_angle_cal_ready)
    cc = structs.CarControl(enabled=True, latActive=True)
    cc.actuators.steeringAngleDeg = 25.0

    # Verify DBC bit layout of 0x6A2 byte 6: bit 0 = LOOP_RUNNING (0x01), bit 1 = REF_LATCHED (0x02)
    addr, raw_uncal, _ = self.packer.make_can_msg('EPS_LINEAR_ANGLE', 0, {'LOOP_RUNNING': 1, 'REF_LATCHED': 0})
    self.assertEqual(addr, 0x6A2)
    self.assertEqual(raw_uncal[6], 0x01)
    _, raw_cal, _ = self.packer.make_can_msg('EPS_LINEAR_ANGLE', 0, {'LOOP_RUNNING': 1, 'REF_LATCHED': 1})
    self.assertEqual(raw_cal[6], 0x03)

    # Uncalibrated EPS (REF_LATCHED=0): hold 0x0D standby and track act_angle; never send 0x4C
    msgs = [
      self.packer.make_can_msg('STEERING_SENSORS', 0, {'STEER_ANGLE': 7.5}),
      self.packer.make_can_msg('EPS_CAL_STATUS', 0, {'BUILD_ID': 0x15, 'ACTIVE_MODE': 1, 'ANGLE_STEERING': 0}),
      self.packer.make_can_msg('EPS_LINEAR_ANGLE', 0, {'LOOP_RUNNING': 0, 'REF_LATCHED': 0}),
    ]
    self.ci.update([(10_000_000, msgs)])
    self.ci.CS.out.vEgo = 5.0
    self.assertFalse(self.ci.CS.eps_angle_cal_ready)
    actuators, sends = self.ci.apply(cc.as_reader(), structs.CarControlSP(), 10_000_000)
    self.assertEqual(next(data for addr, data, _ in sends if addr == 0xE4)[:4], b'\x00\x00\x0d\x00')
    self.assertAlmostEqual(actuators.steeringAngleDeg, 7.5, places=2)

    # Tick with no new 0x6A2 must keep eps_angle_cal_ready == False (no flicker to 0x4C)
    self.ci.update([(20_000_000, [self.packer.make_can_msg('STEERING_SENSORS', 0, {'STEER_ANGLE': 8.0})])])
    self.ci.CS.out.vEgo = 5.0
    self.assertFalse(self.ci.CS.eps_angle_cal_ready)
    actuators, sends = self.ci.apply(cc.as_reader(), structs.CarControlSP(), 20_000_000)
    self.assertEqual(next(data for addr, data, _ in sends if addr == 0xE4)[:4], b'\x00\x00\x0d\x00')
    self.assertAlmostEqual(actuators.steeringAngleDeg, 8.0, places=2)

    # Calibrated EPS (REF_LATCHED=1): immediately permits normal 0x4C starting from act_angle
    msgs = [
      self.packer.make_can_msg('STEERING_SENSORS', 0, {'STEER_ANGLE': 8.0}),
      self.packer.make_can_msg('EPS_CAL_STATUS', 0, {'BUILD_ID': 0x15, 'ACTIVE_MODE': 1, 'ANGLE_STEERING': 1}),
      self.packer.make_can_msg('EPS_LINEAR_ANGLE', 0, {'LOOP_RUNNING': 1, 'REF_LATCHED': 1}),
    ]
    self.ci.update([(30_000_000, msgs)])
    self.ci.CS.out.vEgo = 5.0
    self.assertTrue(self.ci.CS.eps_angle_cal_ready)
    actuators, sends = self.ci.apply(cc.as_reader(), structs.CarControlSP(), 30_000_000)
    self.assertEqual(next(data for addr, data, _ in sends if addr == 0xE4)[2:4], b'\x4c\xc1')
    self.assertAlmostEqual(actuators.steeringAngleDeg, 10.2, places=2)

  def test_standstill_tracks_linear_angle_and_r8c_d3_schedule(self):
    self.ci.update([])
    # Simulate dry-tire torsion-bar twist at standstill: 0x156 SAS = -20.2 deg, 0x6A2 LINEAR_ANGLE (w0) = -19.0 deg
    msgs = [
      self.packer.make_can_msg('STEERING_SENSORS', 0, {'STEER_ANGLE': -20.2}),
      self.packer.make_can_msg('EPS_CAL_STATUS', 0, {'BUILD_ID': 0x15, 'ACTIVE_MODE': 1, 'ANGLE_STEERING': 1, 'ANGLE_OUT': 0}),
      self.packer.make_can_msg('EPS_LINEAR_ANGLE', 0, {'LINEAR_ANGLE': -19.0, 'LOOP_RUNNING': 1, 'REF_LATCHED': 1}),
    ]
    self.ci.update([(10_000_000, msgs)])
    self.ci.CS.out.vEgo = 0.0
    self.ci.CC.last_angle = -19.5
    cc = structs.CarControl(enabled=True, latActive=True)
    cc.actuators.steeringAngleDeg = -35.0
    # At standstill, command must converge to 0x6A2 LINEAR_ANGLE (-19.0), NOT 0x156 SAS (-20.2)
    actuators, _ = self.ci.apply(cc.as_reader(), structs.CarControlSP(), 10_000_000)
    self.assertAlmostEqual(actuators.steeringAngleDeg, -19.0, places=2)
    # Verify 10-frame d3 schedule while moving & active: 0xBA on frame%10==8, 0xD2 on frame%10==3, 0xC1 elsewhere
    self.ci.CS.out.vEgo = 5.0
    seen_moving = []
    for i in range(10):
      _, sends = self.ci.apply(cc.as_reader(), structs.CarControlSP(), (2 + i) * 10_000_000)
      seen_moving.append(next(data for addr, data, _ in sends if addr == 0xE4)[3])
    self.assertEqual(seen_moving.count(0xBA), 1)
    self.assertEqual(seen_moving.count(0xD2), 1)
    self.assertEqual(seen_moving.count(0xC1), 8)
    # Verify 10-frame d3 schedule at standstill: 0xBA on frame%10==8, 0xD0 on frame%10==3, 0x00 elsewhere
    self.ci.CS.out.vEgo = 0.0
    self.ci.CC.was_moving = False
    seen_stopped = []
    for i in range(10):
      _, sends = self.ci.apply(cc.as_reader(), structs.CarControlSP(), (12 + i) * 10_000_000)
      seen_stopped.append(next(data for addr, data, _ in sends if addr == 0xE4)[3])
    self.assertEqual(seen_stopped.count(0xBA), 1)
    self.assertEqual(seen_stopped.count(0xD0), 1)
    self.assertEqual(seen_stopped.count(0x00), 8)

import unittest

from opendbc.can import CANPacker
from opendbc.car import Bus, gen_empty_fingerprint, structs
from opendbc.car.fw_versions import match_fw_to_car
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.values import CAR, DBC, HondaFlags, HondaSafetyFlags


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
    # Above 3 m/s Lever A (0xC1) turns on; below 3 m/s Lever A stays off (0x00)
    self.assertEqual(frames[0xE4][2:4], b'\x4c\xc1')
    # Large desired angle is bounded within +-20 deg of actual angle (prevents windup / R3 brownout)
    self.ci.CS.out.vEgo = 2.0
    self.ci.CS.out.steeringAngleDeg = -20.0
    self.ci.CS.eps_cal_seen = True
    self.ci.CS.eps_active_mode = 1
    self.ci.CS.eps_angle_armed = True
    cc.actuators.steeringAngleDeg = -90.0
    for i in range(60):
      actuators, sends = self.ci.apply(cc.as_reader(), structs.CarControlSP(), (12 + i) * 10_000_000)
    self.assertEqual(next(data for addr, data, _ in sends if addr == 0xE4)[2:4], b'\x4c\x00')
    self.assertAlmostEqual(actuators.steeringAngleDeg, -40.0, places=2)
    # Single-frame steeringPressed spike while armed must rate-limit smoothly (never jump >max_step & trip rsn=4)
    prev_ang = actuators.steeringAngleDeg
    self.ci.CS.out.steeringPressed = True
    actuators, _ = self.ci.apply(cc.as_reader(), structs.CarControlSP(), 730_000_000)
    self.assertLessEqual(abs(actuators.steeringAngleDeg - prev_ang), 1.05)
    self.ci.CS.out.steeringPressed = False
    # If EPS soft-reboots to ACTIVE_MODE==0, controller sends 0x0D standby to auto-recover
    self.ci.CS.eps_active_mode = 0
    _, sends = self.ci.apply(cc.as_reader(), structs.CarControlSP(), 740_000_000)
    self.assertEqual(next(data for addr, data, _ in sends if addr == 0xE4)[:4], b'\x00\x00\x0d\x00')
    self.ci.CS.eps_active_mode = 1
    self.ci.CS.eps_angle_armed = True
    _, sends = self.ci.apply(structs.CarControl().as_reader(), structs.CarControlSP(), 750_000_000)
    self.assertEqual(next(data for addr, data, _ in sends if addr == 0xE4)[:4], b'\x00\x00\x0d\x00')

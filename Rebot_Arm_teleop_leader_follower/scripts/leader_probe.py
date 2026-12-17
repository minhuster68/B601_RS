#!/usr/bin/env python3
"""Read Feetech STS model numbers and encoder positions through FE-URT-1."""

import argparse
import sys
import time


PRESENT_POSITION_ADDRESS = 56
POSITION_SIGN_BIT = 15
WATCH_PERIOD_SECONDS = 0.25


class ServoReadError(Exception):
    pass


class FeetechReader:
    """Open the STS bus and expose only model and encoder reads."""

    def __init__(self, device, baud):
        try:
            import scservo_sdk as sdk
        except ImportError as error:
            raise OSError('Install feetech-servo-sdk==1.0.0 and pyserial.') from error
        self.sdk = sdk
        self.device = device
        self.baud = baud
        self.port = sdk.PortHandler(device)
        self.packet = sdk.PacketHandler(0)  # Little-endian STS/SMS registers.

    def __enter__(self):
        if not self.port.setBaudRate(self.baud):
            raise OSError(f'Cannot open {self.device} at baud {self.baud}.')
        return self

    def __exit__(self, *_):
        self.port.closePort()

    def _checked(self, motor_id, register, response):
        value, result, error = response
        if result != self.sdk.COMM_SUCCESS:
            raise ServoReadError(f'ID {motor_id} {register}: {self.packet.getTxRxResult(result)}')
        if error:
            raise ServoReadError(f'ID {motor_id} {register}: servo status 0x{error:02x} '
                                 f'{self.packet.getRxPacketError(error)}')
        return value

    def model(self, motor_id):
        return self._checked(motor_id, 'ping', self.packet.ping(self.port, motor_id))

    def position(self, motor_id):
        response = self.packet.read2ByteTxRx(self.port, motor_id, PRESENT_POSITION_ADDRESS)
        raw = self._checked(motor_id, 'position', response)
        return self.sdk.SCS_TOHOST(raw, POSITION_SIGN_BIT)


def run_probe(reader, ids, watch):
    models = {}
    for motor_id in ids:
        try:
            models[motor_id] = reader.model(motor_id)
        except ServoReadError as error:
            print(error, file=sys.stderr)

    if not models:
        return 2

    while True:
        positions = {}
        for motor_id in models:
            try:
                positions[motor_id] = reader.position(motor_id)
            except ServoReadError as error:
                print(error, file=sys.stderr)

        if positions:
            readings = [f'ID {motor_id} (model {models[motor_id]}) = {ticks} ticks'
                        for motor_id, ticks in positions.items()]
            print(' | '.join(readings), flush=True)
        if len(positions) != len(ids):
            return 2
        if not watch:
            return 0
        time.sleep(WATCH_PERIOD_SECONDS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', required=True, help='FE-URT-1 serial device path')
    parser.add_argument('--baud', type=int, default=1_000_000, help='Serial baud rate (default 1000000)')
    parser.add_argument('--ids', type=int, nargs='+', default=list(range(1, 8)),
                        help='Servo IDs to read (default 1 through 7)')
    parser.add_argument('--watch', action='store_true', help='Read positions until Ctrl+C or an error')
    args = parser.parse_args()
    if len(set(args.ids)) != len(args.ids) or any(not 0 <= index <= 253 for index in args.ids):
        parser.error('--ids must contain distinct unicast addresses from 0 to 253')

    try:
        with FeetechReader(args.port, args.baud) as reader:
            return run_probe(reader, args.ids, args.watch)
    except OSError as error:
        parser.exit(1, f'Cannot access {args.port}: {error}\n')
    except KeyboardInterrupt:
        return 130


if __name__ == '__main__':
    sys.exit(main())

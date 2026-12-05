use pliron::context::Context;
use pliron::op::Op;
use pliron::result::Result;
use pliron::verify_err_noloc;
use pliron_derive::op_interface;

use common::Device;

use crate::types::TensorType;

/// All operands and results of the an operation have a device
/// must be on the same device.
#[op_interface]
pub trait SingleDeviceInterface {
    fn verify(op: &dyn Op, ctx: &Context) -> Result<()>
    where
        Self: Sized,
    {
        let operation = op.get_operation().deref(ctx);
        let mut expected: Option<Device> = None;

        let all_types = operation.operand_types(ctx).chain(operation.result_types());
        for ty in all_types {
            if let Some(tensor) = ty.deref(ctx).downcast_ref::<TensorType>() {
                match expected {
                    None => expected = Some(tensor.device()),
                    Some(device) if device != tensor.device() => {
                        return verify_err_noloc!(
                            "SingleDeviceInterface violation: expected device {}, found {}",
                            device,
                            tensor.device()
                        );
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }
}

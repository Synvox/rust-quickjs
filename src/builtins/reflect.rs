//! `Reflect` intrinsic (delegates to the object-model ops on Context).
use crate::context::{Context, NativeFn};
use crate::error::{JsError, JsResult};
use crate::object::JSObject;
use crate::value::JSValue;

pub fn install(_cx: &mut Context, _realm: &mut crate::context::Realm) {
    // implemented by Reflect agent
}

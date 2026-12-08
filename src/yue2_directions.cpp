// The energy directions Yue2Stream steers with (yue2_stream.h,
// Yue2Directions::builtin), from yue2-research's paired contrasts (energetic
// vs calm prompts over a corpus of genres, FINDINGS.md section 3), rounded
// to BF16 and kept here as hex so the library carries them:
//   latent   energy_latent_L0_e-1      mean latent difference (64)
//   nar_l21  energy_nar_L21_avg        NAR residual after layer 21, mean over
//                                      evaluations 0/21/42/63 (2048)
//   nar_l9   energy_nar_L9_avg         the same at layer 9 (2048)
//   ar_l21   energy_semantic_L21_e-1   semantic AR residual after layer 21 (2048),
//                                      the "arrangement" semantic axis
// Each is the raw difference of means (scale 1 = one contrast's distance).
// The style axes (density, timbre: semantic layer 24) are generated into
// yue2_style_directions.inc by yue2-research's export_dirs.py.

#include "brosoundml/yue2_stream.h"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace brosoundml {

namespace {

const char kLatent[] =
    "bec23e21be67be653eccbd2cbdf03df1bc8abddebea33dfe3d6e3ed8be093e81bde53ca43df73c043d343e2c3ed1bdaebdf3bd6bbcf8bdacbd18bd73bdae3e8d"
    "bd7fbf083dd53da23d263da9bd5f3d463d773cddbe023d2c3dcd3d91be0bbdfa3ded3cc63d8ebe1e3dddbc8e3d183f333d333d7fbd293ee43d66bdedbe7e3b7f";

const char kNarL21[] =
    "bc9abeb63dc13dabbe9dbf8a3dae3cc9bed5bf10be473ef4bdedbd98bbd03e14be02bf96bf8f3e8cbf153e993f0a3f18417ebea73edb40523f893dc83ee23e02"
    "bc81be0c3ebb3df0be67be673e9abf123e7c3d923d1fbe9d3dfe3e7d3ef74098bf2dbf013ddd3f3a3ed73d22be353d893d6f3ed43d603e0cbe39be133f1b3f02"
    "3f2d3e493e34bdbcbebf3d73be953e073da6beccbf0d3e763baabe9fbe993e0fbcb43f063f0f3ea03f1f3e533ca0bdf53d803e05be513e0e3dc33ee93ee8bea6"
    "3f163b05bcd7be523f03bdd6c003be2dbcefbeb7bc7b3cf73e683deb3ee8bf72bd98beeebcb3bedfbe34be68bee23e2d3e973ea93ecb3ed4bea4bda3403d3f21"
    "3f31c0533f483ddd3dc3be2d3e3fbe393ee73e173ef23e2f3e2e3eaf3fbbbfea3ee53e6c3e99bdf3beca3e91be983ed7bf1abf12be58c0653eaebe9bbf013c2a"
    "3e3d3ee53d043e12be053eab3e21beb13d063ead3e3b3e0d3e37befabe4dbe53bea2bfdebe97bf053d233e3a3d0a3f83bf6fbe99be583e63be2bbec1bc763d6d"
    "3e98bdb7beadbee0beaebdf8be56bba33e713e8d3f193e103e353e5bbf313e753df9c0413ed7be06bf1a3edbbf13beb1bd093d303e853dff3e07be75bf9dbd7a"
    "3e393d7c3f41bd453e38bf0ebf343e8bbe913da53e9a3ef13e523e8a3e873d09bdc6beed3cc7bf853b97bf45be6d3e5ebd35bdb13e6b3f01bdf83f04be93bf58"
    "beb8be883ea4bf133ee9bf3f3ebdc07ebea5bdab3f91be2ebd5cbf17bfd8be253e1a3f17bd923e9b3e173cffbf923c013fc7be8f3e383d5ebbcebe323ec93eeb"
    "be82be54bf033df7bdd83ea03e66c0013d2f3e2bbdd63ce6be613f45bd8b3e363e7e3b92bf243eee3f89be51be763e02bf533e7d3ec8be8d3dca3cd2be123eed"
    "3daf3e913e343f553d6ebe1d3eb3bed43f673e10bde33dad3c26be903ee0bef13f4abec53f033d22be82bf01bd1ebeecbf333df33e0fbf2b3f54be943e853e0e"
    "be973f8abcb33ed43e8fbeaa3e8840a5be7ebf48bdb5bf143b963ec53bd3becdbce4bf173e7c3f2fbc4dbed7bf283e9c3e2f3eb03dc03db53e3d3e88bf38bdae"
    "3e133f62be053e743e81bd6dbdbfbd8fbed33e2fbe11bc89bee3bdea3c1a3eb03ea73e84c0c43dbfbe98bf1ebe423e213eea3ec1bf173f08bf563d4b3df43e10"
    "3cdf3e923d5e3ea53e463e973ec53eecbd81bdc53cdebd1fbc87bda93ea6be723f153e3fbc20be543cfb3e863b43bfa1c08c3f073dc33e6abe4c3cd23f043ebe"
    "3ec43e8a3ea9be02be93c0e03d653ecabed43f033ed33e4a3d64be113ee93e873e7d3e2f3d2a3e2cbee6be203e5abeb63e24be6bbe983eb73fc63f21be83bf28"
    "c035bf373eaf3c9b3e823ef0bee03e01bcf0bd183db13f033e933d2c3e88bf05be353e933e903e993e5fbe27bea7bd83bf09be043e893f78be663e183ed53ef9"
    "be63bf2bbe123cec3f21beb83eb0bf8cbe803da7bf073f1e3f273eb9be4abef43e143ee9bf0dbf1b3f1bbfe9bf3e3d823e083e793e3fbd183edd3e703faf3d84"
    "bea4bf1bbe35bf0fbf1fbc693f653da63def3e75bedd3db2bed1bf10be673d593e06bdf33f063e8bbd133eda3ca6bdfe3e96bdf33f0e3e4fbb583e3fbc363d27"
    "3ce5be02be8f3f203e8ebf08be9bbc92be473d873e3d3eb0beacbda1bebfbe61bce03f083e143b99beb6bcf13e093e7dbd29be8e3e543e3abf79be523e2fbea5"
    "3eb2be523d2fbf1f3efabf96bd593eaac052bfadbf153e8fbd323e413e0bbd493f04be05bb11bf413e5d3f01bf423eb9bf0d3e90be663d343e8e3f88bdfa3e8e"
    "3e57bf1c3ef5bea83ed1bde3bd953d01bc8bbe4ebe89bd9ebf3b3eb83f10bf783de23f09bef1bead3f00bd903a9b3f32bf08bf17beae3c9ec0a2be38be3fbe74"
    "bdd0bee13ed4bdc53e02be78beb43b533d573e7c3ef8bef03e5b3d1dbebf3e0abe91bde6beaabe063ecb3e92be01410bbda7bc823e8bbf15bea73e64be30be49"
    "3f2bbe56be5dbeaebd1f3e4a3f0abfa63f8f3e48bcee3e85be2bbde73f093eb6be873d0abe2fbe50bce93df63e6f3e85bd08bdcc3e56bf0fbe99bcffbbbb3f13"
    "be92bf33beb03f5fbf233f9f3f40be2b3e79bee8bd58bdca3ec73e9abdf2be493f0dbe42bebfbadcbe2bbdf3bcd0bdefbd413dc0be80be783ecdbf3d3f2dbe2c"
    "be23bf21bec53e893c883d9ebc8e3ea83e89be3a3da63d253dfc3f223e92be8dbe84bef93eb7bed9bdb63da33e083e4a3f40be7d3e34be1bbe9d3db3be973ebb"
    "3dd8be143f9fbf1e3ebf3ee9beddbda83fa9bd923e81bf873ee73eafbe4cbe853f343c94bf29be443b133e93c00a3ed5bedfbe0a3ea33f173ea83de7be03be62"
    "3dd63e3d3e87bdfd3e643ce83e9e3e9a3e8cbf0dbf223eb63cc3bea0be6a3ee2bf85be34c07ebf27bf133d193dbebebd3e733ce5bca03ecd3e8b3f89bea7bf0c"
    "be59beb33ee53e463d973f3bbe31bf71bf18beadbe7fbeb13e0d3ea93ebf3eb43f1b3e7abec0be6e3e78bf0f3f023ee7bef13e163dad3cb63c7f3d8bbefc3f03"
    "3ea5bef53ec53dadbee43ecb3f413f333ebd3f1abf18bf15bd993f573d86bee73e883e60beadbb98bf7ebe32be763e3fbef03e8c3e323e1ebe8fbd973d123ed3"
    "be593eddbe163e2dbf323f413c1a3f064005bdda3d703f0abda63ba1be9c3d103de73a993decbef83d87bf03bec43eb13c8ebd6f4102be67beb73deebf9dbe98"
    "be64bf3e3ed83ee63e313ce83eb83eabbba4be15be423e08bea84027bead3df33e9bbe74beaf3e03be523ec0be8b3e13bd8dbf0c3d8e3e95be3e3db83dee3f58"
    "3ea03bc4c02ebf103da13f2cbeeabe083e40bed43e8d3f19be5bbf013e3c3ed4beaebe0bbe5d3ef8bf17be823ef3bc393e0a3ea13f95bed0be853e443ece3e93"
    "be3e3e2bbe8c3ec53de2bcdebf2ebe623eed3ef5be85bf343ee240f0bd15be8c3eccbeecbea5be32be3e3f4f3d97be333ea0bf7c3f74400a3d303c93bef33e49"
    "be143e93be61be6b3e62bf503dde3cc83ee3be623e62bf4dbebdc016be123d09bdffbe903d013f253d1e3e98bdd93e4f3d533f363d4dbe683f043f27bf00be21"
    "3facbea1bd8e3f0dbfac3eb7be55bb2d3e483e683ebc3e15befa3f0a3f873f95bc033e07bddb3e96bcc03e073ea1beefbf983ec93ebfbccabe68be54be193de2"
    "bd14bf01bf253f0abe273d213ee7bd3fbee43e92bdb63f60bc6ebe84bd303e82be1d3e2f3e94be27bcc33e70bd803e8dbeffbdf13f6a3e2f3e283ebfbfe23e48"
    "be2bbe313de43d75bcbbbf0cbe623f10be953f0c3ee13e813eb13e70be38be92be8ebe88be253eb63db0bd4d3deabe5fbe96bf4cbe58bedb3efa3e39be2dbecb"
    "3ce7bf103eadbe5c3da5c005bd86bec6bf523eb9bf0abef33ecb3f02bf2b3e1dbeabbf413ea53cc03e6f3e4a3ec13e4d3dbabe9dbe19bdacbed33f523eadbe25"
    "bf07bed23e2bbebe3e93bb78be81becebf4d3e0e3e17bea93d8d3efd3f6abec73eacbf043d9ebf00bd03be1fbd8bbf6d3c9b3d3abef53e033e33be61bf17be92"
    "3d013e513ec63f0ebcc4bc0cbcebbef13e37bf17bedebf0040d93f123e1dbe2abd15b8d940383e593ded3db5bf6bbeefbe933e8d3e443ed73e5cbeabbde7be5b"
    "be3fba9cbe133e293cd0bdeb3d033d8c3f22bd263e18bdef3dfe3ebc3e77be733c48be213d993f8b3d863ef03f0ebde83ed23dbe3f04bbc23c863e473e973dfc"
    "3b5ebe253dc0bf0b3dd5be84bd86bdd23f24be94bf813f08be5ebebebe78be893d97be583cba3e5fbedd3f063dbd3f07bd6ebed73ea6bda73efe3f143fa9be93"
    "be81bd8dbdd4bf07be2a3ea43fc23ecabf04be79be1abe7e3e043e5e3ed83ed43dde3ecd3d433ea9bd893e1b3ec23e85be94bda93ec83eff3f53bd5ebf28be15"
    "3cbe3d49c01dbd7dbd3bbea63d30be13be9ebbbd3eca3ef43d8c3e26bea83f21c02c3ed83eab3d033d963e0fbde5bf36be5ebe433e803fbd3d80bed33c873da2"
    "bf45bdc3be163e6e3e993f113d36bcee3e91bec83f31bdf23e86bd4ebe8b3e823f41bdb7be3e3ea6bf2b3dcbbdfd3da93fd0be603c453f173e403f11bea7bc08"
    "bdd53e13bdf83f0b3e193dd1bf05c0133da2be07be903e92bcabbdfe3ec3bf0dbcc03ec53ef7bed73e14be4cbf0abea23da7bc23be2a3e77c05a4003bd82be09"
    "3edabe11bdc53ea93e8b3c8c3e763ea43eb3beaf3e0840803e6b3e253ee2beb03f15be65bf103e773d3a3fc7bed33e63bf013cc7bf04be9fbe4e3fa5bea9beee"
    "be833ec23ef5be7cbe903e493e14bf1bbe4b3e843e843f133f79becd3d8abe75bcabbf7fbde43f2dbce5bd95be803ede3f3a3eb8be8bbe533f05be8e3dd73e6c"
    "3e5cbe96be48beb2be80be363e9ebe5bbf1d3f50bf103e03be853ee63f40bf053db0bf533ef43ecdbfb23e8fbedf3e10be1d3e843ef6be05bf4d3eba3e8c40a1"
    "3e12bcfa3c52be143e7b3ff4bdc93e883e8bbf423e8a3b8e3f0abeb8be193d10bec73e80bf05be273e2cbf1bbe65c07fc0063e833e90bd953e4f3eb6be883e2b"
    "3f173f16bdbb3f833deabe01be203e6abe073ec7bd103e3cbfd2be92beb5be34be583ed83e7fbe8b3e733ee03f34bdf33e03be85be313e13be1dbde8bf613e73"
    "be21bdd5bcfabefe3e10be6e3d7b3eb4be323e18bf0c3d663e9cbeb2bd36bd673e633e123dcabe933d91bdcf3f2dbe253e87be87be94bf4bbf01bec9bef0be8e"
    "bf17bfd9bdbf3e573ed0be2b3f303dc3bf3bbec8be8ebf143e913e3a3e36bdf83eedbf5f3dcabf243dbe3e283e49be81bdb1bda33f31be86bef73e10beecbf68"
    "3db1bf0a3d25bfab3d77bc833dc1bd90bf083eaebca540583d263c783f5e3fd640ca3e31bd7f3cc23f1a3f163f283d36be903f1bbc01be4f3e7b3e17be4f3e9c"
    "3ebdbf50bd023eaabcc1bed43e05be27be343e8b3dffbe66bcbcbf3ebecb3dcdbdf93f1b3f5abeb33dcebe99bfcebee2bdf23f033f25beca3eabbf533e943e4b"
    "3e353ee43e3abcc6bef5beaf3f88be08bfd13dea3e34be5a3db1bf1a3e813e6dbee8bea73f443e2dbe81be903e74bd05bc63bfe1bdf03e343e643e843d313d9e"
    "bf17be803c35be0ebe2c3ef0bcdbbd9d3e0dbf12bca43e973de4be73be6ebe8c3e15be0ac077bed73d33bd81be9bbf00bd8fbd41c069bea8bf213cb53d4abec2"
    "beea3ec63d19be2b3fb3be263e61be6bbf263f88be88bdc7be51becebe6abf243e93be44bc2fbe32be883ea53e4dbdcd3e813e17bea63ceb3d6abe8dbdbc3ee6"
    "bf0cbed43e8dbeecbdba3fb93e883f243ecd3e2bbf2bbbd9bd713e7d3d14be42bf6a3efd3e26bebe3e01be3d3e62c025bde0bee4be83bf33be2abef23c5ebe56"
    "bd043e31bea1bdc3bec73f28bed53ec83f293e2d3ef23e82be413ea53e6e3faf3f373e853f94bd95be62bd3dbf6fbc9cbef4be973b1a3e7bbd2a3eebbd213e61"
    "bd063ecbbeec3ed73e9cbf03be4fbdc33e45bf103fb5bd88be4e3ecd3f56bf653e0c3e93bde93e143eb53ecc3eadbf053df03de83e2b3efcbefa3f7b3df03d90"
    "3df8beadbd46be69bf9dbddfbec5bf203ebb3b893b9d3e853ee4bd6dbe2b3ca2bec8bf4dbdd73f26bf23be8bbeb4be603ee13ec03eb53e2ebed23f0c3e09beb1"
    "bfecbecb3eba3dbb3efabd9dbd90be823f273fbc3e35beac3ed53f30bebabe90beddbc273ea5bf02bcbebdc43f8dbf23be173fdd3ce13e88beb23ec6bbe9bd99"
    "3c2c3e6dbec83bfbbc69bf3f3e9dbf1e3efcbe8d3eeabedebe16bd2e3ccb3e373f05bf29bed13e133e84bd953f443e593cc53e9d3f24be61bddf3f1f3e863d4d";

const char kNarL9[] =
    "bc0bbd2abd9d3bab3d9f3b173cb7bd9ebcaf3d98bcd33c6a3d43be21bcdabca8be2cbf0c3cfcbd083be73ccebd5ebcde40463dbb3c5a3f87be1a3cf93db1bc88"
    "be8cbd0bbd5e3d0cbb2dbd873d38bd40bd8fbc333d89bccabd4f3e3a3d86bcd03c22bd783d033ce23e27bd18bc90bca03d2fbc803d8abc36bcb63e20bd09bddc"
    "3d72bd0ebca73d21bd553d0b3d22be113dabbdbe3d933d5b3e033e01bd08bd6a3d7c3e223b57bd853d05be163c48bdc43cd6bdf23dad3c2cbdc73e553d3abbd5"
    "3d16bd1f3b183d30bcef3cb1bff63e233d96bd5c3d55bd3a3d98bc943de3bcbc3c573b323d35bd473df53c0c3d933b693dc43d96bbb4bd3dbe313dbfbec93e33"
    "3d48bf27bd483cf63debbce93d033cf53d4dbd973cbe3d4a3c3dbc223d1bbc9e3e17be89bd1dbe223dba3d693d973cefbc25bda2bd3dc008bd6b3b8a3dc2bb35"
    "3c79bd35bd2f3e3e3d663e0bbe363da33dc73f45bc973b53bdadbd83bdb8bd0a3d01c0033b97bcbcbe0dbb23bd6f3d6ebbf53de23de53be73dafbd413e33bdca"
    "3d243d8ebc823d42bdf03c9d3dbc3d963bf6bce2bda13bac3dbfbd8a3e1e3d5b3c86c021bd26bd9b3e23bdb2bce7bdd8bdbabc82bd0abd5abdd1bd61bc2b3c2d"
    "3c973d303d93bd1a3d58bd423c403d68be133e363cbd3c96bcfb3c943e89bd6b3da93d52bcb23e4e3c37bdb4bd9c3d873e46bd263dfb3d4bbe0fbdfbbd44bcb6"
    "bcd7bd033e0a3d2e3d063d80be2cbe263e3bbdc23d543d193dbe3e2f3f393a2c3c3c3d993e093d5a3ddebdb9c0093e0d3d8ebdb83d49bd2fbd8c3e02bea3bc2b"
    "be5cbd67be083de0bcba3e133b1dbdbe3cc53df9bc75be14bda5be1e3c803b27be7eb99f3d9d3da5be33bd25bd0d3df13e023bf9be463d22bd10bdd13e2ebe19"
    "3cfebd903e13bdd33caabdc33c493cb43d3fbcf5be27bc913c043c24bcf53e0c3d2a3dd43cc13d2bbdd33d30be0a3de63d1cbbc7bd98bf1dbd9bbe1d3dc8bd7a"
    "be0c3e203d2dbd22bdc83e103d1f40203debbde5bd04bdc83d243d103badbb89be303d6dbd93be0c3ce9bd42bd8cbc62bd40be0cbcb23dbdbe073d8c3dc5bc3d"
    "bc50bc8abe573d203d3b3cd2bca53e28bda43cc7bcf7bcfdbdbc3e01bdebbe033de13e22bffebd8a3cacbd34bd9e3d7cbf8d3af13d38bca6be0b3d62bd723d8f"
    "3d163df5bd5cbd93bda63e80bda8be0abe203c1bbd953cd1bd19bdd9bdde3ea73c8bbe06bd9ebd043dde3cf3bd6b3f98be67bce2bc44bde13d1ebd88bad63cba"
    "3cf13cf2bdccbddc3c54c0543e413ba93cf73db13e28be333dcf3dc83d97bca8bea23ca83ee9bd8ebdc03c34bdcd3d5abc19bd113e17bd493ff83d903d16bdf3"
    "be273c583cacbda13e213d623cbebdf63ddcbd183d963e593de93e6a3d953e11bd073dd83c9c3d62bca03d0e3cb1bdd93c8abd35bd353cd9be2c3dcd3c9ebd43"
    "3e47bdd23de4bd3abdc6be163e0b3bd53e0fbde23d27bd2b3c273c3b3dc4bde43dc7bd84bd72bc29bd823d443c49bdd23a5ebded3c4d3d76bd3a3d2a3c2bbd5b"
    "bdf33de53cb3bdb9bd813e1f3b723d4e3ceebdd73c61be0ebdc03e02bcd43de3bd73bc3b3d03bd7a3e143dd5bcfdbd7f3dd8bc08bd343d8ebc32bc9f3e09bc7c"
    "3d12bc15bd49be173dae3e4f3d50bd76bdf63d013cf4bda9be133cc9bd71bd393d28bbb2bda8bcd73ebbbb813d96bd1b3c34bc52bcb0bd193cecbd723ddbbc52"
    "be0b3d033e19bd72bd8e3df2be4bbdeabd54bf96bca9be1dbd223db0be203ae83d533d483d8ebd77bd583e5f3d12bc7bbdb43da83d78bdd33d50bda5bd323d1b"
    "3d233d023dcc3cc3bd14bd353e24bcb739c0bd633cfbbcd1bd4fbc663c063c45bd2b3d0bbd7cbd193c5ebd76bdba3d93be373e0fbbb73df1bdd6be1d3dd33e7a"
    "bdf93d1ebd853b9c3d063bd13f643d64bde6bcde3d323d60bb8ebd1cbd62bb9f3ced3dc73dddbcd2bccf3cb2bd7a40dcbd3fbd17bddf3e0abd6f3c7b3ad93e4d"
    "3d163d963cf53da93d053e18bd73bd833e5f3d123d5fbdcf3c0fbc3c3db0bd02be3f3b2dbe8cbdaa3d3ebda1bdaf3cafbd4b3d31bc6abcb6ba9b3c92bd19bd13"
    "bd8d3e183cc2be513d943d333dccbd853de3bdc93d403e363c973d663e353e2cbd053e1fbc4f3e22bd20be1a3d293d7dbd9c3e31bb3bbdcc3bc73d1e3c313d92"
    "3d3d3f36bc943cadbcbf3cc6bd023c0d3f1c3c0cbe4e3d66bd343e123d9bbc71bdad3dd93e0abd34be203dabbd92bdc43ca23c45bd16bdc23db939f0bc92bce1"
    "bdb13d743f853c783de13d133e313d0e3e843d44be04beec3dbe3d3bbd9d3d3b3dbcbd5abe0f3d653d933d93c05a3bb0bd0d3e78be74bc72bd5abd0abf613c82"
    "bdd6bc9ebcf53efa3a98bc4e3d6d3d6b3d66be14bd1cbcd33de9be85bd923e23bde2bd2ebe3ebcb93df93de23dadbcf1bcaf3d4f3d3bbbf33d963f81bd093d27"
    "3cdbbcc6bdc0bc4ebd013d3bbe79bdf03e283d9dbdd43d923c363eccbd1cbd813d8f3dfc3e58bbecbd7cbde43e42bde3bde3bd543df2bd633f54bdab3e44bd27"
    "3d61bdb53e03bd57bcb13d0fbd313c6dbd9cbccebdcfbd553ba23e0cbe073ce03d623c06bd8b3dfebe2d3df13f3a3ca73c053d783b44bdb6bf093db13d4b3d56"
    "bd0fbdb0bd853d23bdf43c253cc5bd4ebad1bd9f3bb5bcc63da43d3cbda63d5bbdcd3f153b0ebda1be33be04bdbf3d90be20bdea3faebda23cdc3e11be523ced"
    "3ddfbd63bc4cbd1c3d663d8fbe28bd94bce43d7bbd713cb8bab83f10bdf1be043cdcbd7ebcb13d6f3c193f733cea3d553dfb3e3bbe303dce3d963e39be22bdc4"
    "3d413e1bbedf3d1fbd683de0be0bbd9a3f0cbd843cdfbd0abc4b3d3dbdf0bdffbe623d1dbe0f3ddf3d77bcc03d1abec3bca8bdd03dfd3e08bd73be44bd513d8f"
    "bddebd2fbd5bbdafbce3be45bec9bbca3bba3e3ebfb83dbabdc2408cbdea3e2bbc9e3dc53d853da8bc723e853d1dbc0f3e1e3ce13d123e21be0abd8d3c803d35"
    "3d5e3e40bc663e013daf3d193e573e15387abddd3e3cbf60be32bf63bd3e3d8e3cc0bddabd823d133c42bdd43d25bd90bbaebd403d7ebba73ddb3d453d8bbd3d"
    "3f6fbdd53cc73bac3d3aba9dbdc8bf08bde33df4bca53dc3bcc7be2bbd683f7f3d223e6c3dc03cf9bc07bd383c25bc47bd643dac3ca33d14bc5abd56bd8fbe25"
    "3d09bcbcbdbe3afa3d61bdcf3da63bb23d83be2fbd133d00bdb53d13bdc33d713d24bcaabd953d8dbdb1bdea3cfc3e1b3e28bd303dd6bdb6bdc33e07be033d20"
    "3e0b3c623b783d133e29bdce3c2fbd5ebdf8bd733dfdbd4bbe16bdbebcf4bcbebc99bd7b3c4e3dd1bd7abe183e3ebcf23bd6be6cbd693d943d26bde93da13d00"
    "ba44be473e8fbd3d3ee2bdf9be513da83cda3c6f3abfbda03e5dbdde3e2fbf09be78be07be153d0cbd6e3afebd1e3bf1bcc33c9fbd61bbb9bd4b401a3e0bbc91"
    "3cb2be743cbc3e4a3e1dbe3cbe0a3d2ebd86bdf23e1bbce4bac8be1b3dd1bd46bc0fbe1cbde6bb03be603e93bddd3dc7be973dfe3e87bc0f3d073e04bd073d24"
    "3d98bd11be09bc25bc573e04bd363e0a3e03bc52bd743e203f133e113d9ebb653eefbc283fb5bccfbd8dbd86bd4dbc9cbe083e1abd9c3cab3e213d28bd9cbe60"
    "bc613ddabc953df4be30be203e493e073e4cbe19bd5c3d763dafbdcf3e1f3ddd3c8a3d053dc33e203d123c8a3de73d523dc1bd8a3d513daa3ce9bae53e103e56"
    "3e1a3d973d173d5a3d18bd0fbe5abd11be2fbd8ebe65bd3a3dca3dbbbe263db2bdddbd993d423ce7bd53bd5a3e00bd3abd383dc7bc47bd0fbd973c323e293cf4"
    "bdca3d75bdeabe563d25bd723d82bd0a3c85bd41bd17be29bdc23d0c3e203c03bcc8bd91bc43bd733d8c3d57bdcc3e4c3da0bcc33e34be1f3babbd453e603dcb"
    "3d4bbd9a3d32be65bdbabe03bcd1be1f3e02bcd33d11be2cbd413de03e4dbdacbf10bd4e3e0e3e54bcd7be4a3d18bd573dc1bd443d8f3f373dbbbdee3ddbbd7e"
    "3d28bc3f3ddabe1bbd2a3e053da5bd62bca1bd7fbc83bd9e3bd93cf93e72be0b3e603d31be143d81bd683e14bcc63d5b3ee9be13bd243eafbddebd75bd23bb3c"
    "3bd2bd5a3d1d3dc33d693dc4bdcf3c333e3c3e03be0f3b0f3e093e3a3d923bf13d5e3da7bdf8be253d8d3cd7bba2bdc23e1c3c84bf3f3c2bbe58bde2bd543d90"
    "be033d833bca3decbba73db7bed63de23bcdbdca3f8f3e043db5bdb8bdd9bd473b1dbb963d84bd2e3d634003bcf33b30bcc7bc903d05bc76bd19be12bda63d41"
    "bdb2bd44bdb93ca33d3abda13d233e153dfdbca6bdc0bcd0be3cbdb43d013de63d96bea6bd803c86be913ddc3d3a3dd0bcf23d7cbd30be1f3e56bd3a3db53cf1"
    "3d1cbc68bd94bc5e3dd63c983cb03ce63c723db63d163e543c6cbe12bd79bdc0bde4be433b7ebd36bf363cd33e5f3da1be053e103cfdbd673d923dfabe14409e"
    "3e44bd123cf2bdbb3d49bf58bdb4bd7c3e58be15be323d8e3e15bd02be20be243b3abd883e2fbc59bb5c3ed3bd89bdf63eb2be043cafbdf0bd003d883d813dc7"
    "be0e3e04be23be463cc8bc703d8abc06bdcdbce83c31be61bf4b3d9f3d9b3dd13dfb3f4f3d0abdad3dac3e033e8a3da03b513e543e03bd9e3d053e11bd973c05"
    "bd99bd36bdf0be10bd61bd1ebc81bd093b813c6bbcf33c0cbe0b3cd2bc1ebdebbabcbd593f353ddcbd8bbc52bcd23c9cbd9a3bd13ae8bd223cbc3e26bd92bc40"
    "3da83c95bd4d3e233d973d4ebdf0bd99be6f3cf1be02bd96bcd83dbdbbdd3d6d3ca73e8cbda7bacb3e60bd1d3d0fbd42bd903d95be14bcb23e263d34bd973d8a"
    "3e0ebe083dd53d873e0bbd4bbe35bbbbbe17bda13d7c3e853cb7bb66bcce3f083f1fbdd53dc83cb83d943e073d85be233da43bc7be943e0b3e233d93be103d81"
    "bd2fbfc1baa33bc33dc73e14bce63ce2bd743da83cb7bcb23c6dbd14bd8bbdb13dc2bc28bd85bee1bd17be3d3d973b823defbd07be0c3c22bd103db43d93bdd5"
    "3d8a3d74bd883d78bc4dbd8bbd9b3d9dbf273e5fbdb2bc9c3cbfbe3b3e1e3cbf3d3ebe883f503d96bc48be113b193d093e20bd703e8b3e7e3e063e0f3d62be01"
    "bdee3d78bcd1bd0c3dc33d703d64bcafbd68bd313e433d98be68ba9abd69bcbc3d473dd4be65be123c253da13de23daebdc43cbbbd88bdd53e0fbd32bd6bbe2b"
    "bde13d9dbd2e3b66be3e3db43d47bbebbe73bde93e2dbcdebcd73d033b1d3d463df13d51bf1ebcfebcd53da23b833e0fbf60bcbc3e09bc3f3c863d99bcb73e2b"
    "bd52be773c9e3decbb773d313d443c103e493d5abd0b3cec3d383d323d253e223d9ebe283d8cbe223b473d63bd9ebfe23dfabd3d3c923e50bdc83d473e17bdcf"
    "3e09bda2bcbcbe3a3de23dce3d593c5dbe293d0a3d583e09bdddbc74bc183fdfbd0b3d14bda4bc173ca4bb94bdfc3d43bda03e773b673bed3d0dbc173cf53bb3"
    "bdb93b59bcac3d6e3e63bc58bd46bdf43b903d7d3fb7bd053dd93c81bdc6be22bc503d243d9a3c5a3d44bc5b3d3cbd29bd8b3dbf3d823ca8bdc33d783d9dbcec"
    "bcef3d9abe13bdb4be02be073d89bfc3be5f3c133b3dbe1d3e0e3cd43d3ebdf4bd72be11bc9d3df5be1b3e0d3e213de73f5abd01be13bc993ddd3d4e3dea3d02"
    "3e01bd9dbdfebd923dafbd83ba16bce2bd3e3e5abe333c7c3c0bbcc2bd58bcdf3d1a3c28bd52bd5b3d603db23e833ce43e0a3f8e3d983c90bd80bd07bd9d3d87"
    "3a05bd77be323ea23dd13d923cd83e113f163d6f3d03bd9cbe6ebc69bd643de73e08beabbe073d9d3c723e043e493db8bd3c3d803ca83c813dc23d023e83bc31";

const char kArL21[] =
    "3d05be52bf193e56bedbbecdbeb1bf753f2e3eb8bf243ea4bea2be58bf923e63bf753f933f9fbf053f6d3f9dbf73bf704104bee23e85c08abefe3f463fe83e37"
    "bf1a3daebe813f693f1a3e82be3dbfb9c004bf0abf16bedbbf023f773f46c064beb23e523dd5be8dbd5e3fedbe6b3f773e633f3d3ea5bf92bf3dbf0abdf73f82"
    "bf203e15bf773f1c3eaf3d8bbe87bf673f543f983fee3cf5bdb93de13fe13e6abf6b3ebabf19bf92bdc33eb3bf683d923f533ef5bf81bf803fbabd1e3ec4bd1d"
    "3f853dc83f97bfdc3e783f91c024bf183f2c3b563f04bfad3e32bf6c3fd2c0053fca3f34bd4a3f393f8f3ed63f08bf603e873f04bf1abf79bf023e953f063f9c"
    "bf44bf983e59bf8a3f0f3de53eadbf6b3e91bfa83e1f3f1d3e6c3cf0bee63e193db13f46bf3cbee4bd763f8dbea3bf833e1e3e563e524029be6c3efe3dee3f8e"
    "bd11bebabe303f2bbff33fc1c0913fa5beecbf913ea83de8becbbec1bf16be7c3d35bf01bf6c3f133c1abe86bef0bf7a3f55be9ebf2a3cf33f023cbabec2be28"
    "bf403f91bfa1bfb3be3dbd8dbc5cbd943ea0be813f3bbf013e803f053f7b3f9d3ecbc0033f1ebe6f3d923f85be89c0093b823e3dbd6c3f803f92be1d3f46bed2"
    "beda3e06bf8fbf8cbd31bf593e70bfebbb3e3df6bf2b3fadbf13beb9be7c3f9b3f893e7abf2fbf033f163f533ec83fedbf47beb93ef1c014bdfd3f9a3d953f6f"
    "bf083ec03f263fd43f4e3eff3f6b4041bf343f283f433d86bec240153f8ebfab3f843d29be433ec7bfc93f79c03fbf6bc0053fafbeecbde93f1fbeedbddd3faf"
    "bdc73f173e7f3fc9bf3fbf6c3f81bf213ef53d45bc0e3eedbf8b3e71bfa83f1cbe84be33bd993f2abf8dbedf3e4dbea5bdbebe893f0b3d993eda3f9a3e0c3f4c"
    "be783ee13ebe3ab0bf72bf7b3e203e6f3f453e35be7a3eabbea33ec13efebec0bef83e9c3f1cbf05be0dbe94be26be813f053d15bef6bf17beec3d6dbf033d92"
    "bf613e8dbe1b3f543fdd3e7dbdec3f6d3ea03f38bf6dbf11bf20bf3d3e88bd3e3fa03e8a3f56be9a3f133f3dbe703f373eea3ee6bf95bf9abf52bf44bf4c3ec6"
    "bf7abf273c873bd13fde3f8bbf443e163f2d3f433ea6bf35bf1a3f3ebdcd3ef3bfc93f88c010bf22bf4d3f403f0ebed3bf463f04beafbe973f2d3e3b3ed23e94"
    "3c2e3d853d85bde23e2c3d3cbefa3efcbf0fbf9c3e5d3f913fb23f07bf5d401a3f763edebf43bec73e0abfa4beb8c01a405bbd2f3d11bc8dbc4e3f793f8cbf38"
    "3e133f9c3f36bf09beb9c030bef83f413e04bfaabec53f3dbe29bf074116bf33bd603eaec105be083ee23e053f48beb33ee2bdc3bea4bf6a3d07becc3f193f1f"
    "40573f4a3e88be85bf81bf0dbed33da13e973e023efd3d8dbe76bfd43f2cbe8e3f573f823f2d3f6abf98be2d3db23ea5c0013cc9bf413e583fdbbeb8bf8bbe10"
    "bdacbc3e3faebecabf40bfb2be803eacc006bf123f943f6dbf3d3eac3f3e39f1bf89bf77beae3ea9be9fbf1d3e363fdfbf2dbf4bbd743fb8bec0bcf34008bf94"
    "3effbcaabe253f393f95c07240a6bf1b3dedbefcbed140023e2dbe82bf903f3abfa7bf0b3e0e3f2c3f063faebefc3f2c3f7c3f5f3f87bf36bf81be32bf413c96"
    "bebdbdae3dec3eb73eddbdcebf58bf6d3e32bf3fbf103e40bf873ecfbf0dbf24bfb43e303bf8be4cbe423f81bec03ed43e4d3dc13f5cbfc33fa13f593f8abf96"
    "3feebe58be7cbf9dbedfbfde3d823f7abe45c0a9be7a3f923ff33f48bf1abfc03a7ebec93e873d7cbe783f63bf5cbfc53f923f73bf16bf983d6bbed03f02bf8a"
    "3ec4bfce3ec0bec4be7abdddbe2cbe383f013f4cbf0abeb4bf08bf3d3f4e3eb73e8fbe04bfb93e41becb3f193ed1bdeb3f1bbde13f593ed13da53e253e8e3f0b"
    "3f803e87bd2a3f3c3f17bee83f4cbe903e85be11bcdf3e493dac3f143da3beb2bf35beadbebdbe873f81bf1fbd98c00b3f91bf65bfc23efcbe70bff0bf2ebf13"
    "bf42bede3efe3eadbf47bf53bf963edabfab3e8dbe49bea7bf7f3dd33ee8bf763eb73f9ebf03bf3dbe98bc0c3ef03f383e3dbe243ea83ebc3ecfbe90be6bbd43"
    "bf0cbe3ebf0a3b40bf833e543ec93ef93ee43de8be3c3f47bf0dbfc6be7d3d15bf463f163f1a3e103f283decbd2cbf523ed93fadbe9fbf32bf383da6bf203f6c"
    "bf06bd9c3e09bee6bde03dbabf003da7bf923f1c3f74bf3abef7bfc63f873e7abf193f20bf6b3eebbf7f3f4cbf033f35bea6be143f2e3eb7bf9fbf1bbf4abeec"
    "3e98bf49bf40bf9ebf3f3fe1beddbed03ea63eae3e263f25bf21bf75bfb63d2f3fd5bf463de83f3abf0bc0023fd9be31bfb63fb3bd0abff6bdc6bef8c14abf3f"
    "3fd5beb63ecc3fac3e06be83bf1a3e173e173fc5be6fbeac3d92bf9ebe90bf2bbf063f21bf86bf39bf07bf11bf27bfca3f553e293e1fbf773ea3bf683ec73e87"
    "3f873e12bdd0bf023f993fa1bf7bbe854005bfa7be3fbe553f343f18c01cbf433e44bf673dc73f3b3f54bdabbecb3f5bbef8bf963ec23e7f40df3f0fbf803e02"
    "beb8bfa93fc03ec8bf183ef63f083e033e6cbf123ecf3e17bf333ea53e7cbf01bd07be9b3e7c3ea13e193f6a3e84bdd7bde23e82be5f3fbb3f1dbfafbf88bf96"
    "bf9dbf51bfabbdeebf63beb63f993ee9bf123ebf3f083ee5bf13bf01bddb3f94bfe4bf963f87befebdcc3e32be533f8dbe99beed4182bedf3ed33f1b3f743f82"
    "3f7ebe5abeda3eb4bedbbfb03ec8bda03f9abdf4be323eddbf5f3fcd3f8e3f4dbd913f803e9dbe65be603e753e813f3c3f023f953fc33f213eae3ef33cb3bec9"
    "bd923ed2c0f83f7e3ef9bf07be2b3f803ee8bfa23f52bfad3e47bea4bec6bef03ed43f443ea1bde43f1dbe323f83be4f3f41bf6e3e71bf60bf9d3e73bf03bd46"
    "3f6ebeeebe9fbee5bec53f8bc08a3f5d3ec2bd9b3e98bf44bd2440b9be923f863fbc3fcb3e893f773e7d3e973f01bdbdbe82bff03f12bf753e583f2f3f1fbf1a"
    "3d9d3e843f85be39bf91bd08bf083e90bd7c3f663ebfbfa23f3ebfdfbe1bbe25bf45bf93bebfbea83f9fbfb1bf4cbe90bec2be26be1ebf8a3f0ebf23bfc43ef1"
    "3d19beb6bec5bed23f9bbec0bea13c283f8d3f9dbd243ed03f6e3ee3bf8abf7fbfeebe6dbec3bf1f3ef63d8b3f35bfdc3dd7bf5bbdc8bf993ed03ed5bef93ec5"
    "3ef5be5f3d4cbe24bfacbcd43f143e82bed03d32bbfa3ef1bf84c006be983cacbf26bc4b3e4ebdb5bf403f213f063f733f0d3eb93f203ebdbd9bbf4c3f993f9b"
    "bfe3be413e10bec83e743e3fbf433e9fbf963e983fc13f2d3dd33d73beabbf18bf583f6d3f8b3e433db8bf2bbcdabfa0be31bfe13f42bcbb3e313f7ebfa13e55"
    "3f103e60bf163ebdbf2740083ebfbf3e3eb3bfd93c91bf353f313ec13f9c3ee9be07bf3ebeb3be2a3fa9bdbebf0fbf0cbf04bf393f99bf17c012bd4ebec8bdbb"
    "3f71c0043f803e5d3f223eb93e083e85bf0d3fdb3fc2beb84018bf5abed63ee33e68be07bee23ef63ecdbebebf0c3ee6bf55bf2d3f21bef33f313e20bf823e88"
    "bfba3db9be3ebe9d3e8d3e5cbecf3f1dbe49bcfdbe733fddbf82bfdabf2fbf7ebf4c3e04bfc73e9ebf883ea23e76bfab3effbfb23efabf3d3f15bead3de3bf87"
    "be94bfef3f7b3f19be51be133de3bee73f35bf213f3dbefd3f843f6a3f813f363e463e6fbe323f51bef63f3bbde73f1abf543e4b3f413ebfbf0040c63f8b3f58"
    "3f153e883ba53e2b3eaa3efbbe563f8f40053ecabfae3ebfbf743e15bf913ec0bfa0bed03fc83ec53efd3f303cb33f8e3f08bf183f8bbf793ea5bed6bf98bee9"
    "be9b3fa93fa2bf33bf3d3e91c0953eb43f8b3facbf243e0d3f9d3f193ec53f8c3f39bec0be693dbf3fe53f80bfc63f9cbe263ecebeeb3ec73f19be85bf643d9d"
    "3ef9be80be9d3ecd3c96bf22bfccbfa83f7abdd03e533f2dbf013f463ef73d4740e63eb53d53be3f3ee2bf77bf363de7bf3b3f8c3eea3f1dbdab3f6dbe783fd6"
    "bea1beb23f103ec63e873f003d923f973d9e3ea13fbdbd66bd09bd593e56bf13be76be853eecbf5abf12bed93eb3bf36c0a93fc63ed6befd3e5bbfa7be11beec"
    "3e8bbe36bef03f823e93bffb3e7d40033f8bbf5d3f843f183fbb3ed03f3a3f563dbebf523f04bc5a3ee9bf253f763f203f29be8fbf4c3f8cc0b03f253f0e3d8e"
    "bf93bf38bfa9bf173eb6bdde3f743e823e893daf3f053e62be913fa53b993fd3becc3e9abe0bbede3dda3e95bf33bf3fbfb83f123cb6bf05be853e23bdc1bef5"
    "3e643d95bf9a3ec8bebfbe28be923ca83dc8be9f3db73e4fbee03e9c3f4e3f62bf26bf24c0303f0f3f943f4abf47bebc3f1f3f84be79bf0c3dea3f623dd43f55"
    "bd803dd83dfd3f903f883dc6bd893f5fbe80be483efe3d39be61be6c3f9e3e213decbe993f023ec140313ef7beea3f22bfa4bf6e3f133da23f083d11bfc13f86"
    "3ffcbeb13f1a3ead3e61bf02bd9abe0abe4b3fe8bed0bf5f3f39be5fbf873f11be813e4a3c003f6ebfaabf313f6540333eaf3fa7be833e173c7c3f37be483da5"
    "3eb8bf3d3e1cbf523f4d3ecabefc3cae40093f48beb3bf983f47bf2c3f1fbf923edbbef93db43e9c3b0cbf22bfe53e36bff53f2bbe2ebf40bef43f923f573da3"
    "3f04be1cbe74bfadbf733f42c044bdc7bf443f593f83be3a3f7b3e79bf3cbf9bbf15be123eaabf193fda3e9abf32bfa83f053eb7bed43dedbe74bef93c8bbe2f"
    "be84bf573fa73f97be38bf01bec1bed7bbe03d573f0f3f023f233fa4be5a3d363f42bf4fbe52bf363ef33f2cbf87be0c3f3bbed23eac3f02bed4befb3e0b3ee5"
    "bee2be87bf243f5abdd73e50bf8dbec3bf54be253f90bdce3eb5bed2bdf33fc8c0743ea0bfabbe2c3f41be4e3ec03f8bbe0cbd883cf53f20bf4b3dad3e0ebf04"
    "3fc63e24bf33bf05bf42be0bbf0ebf9dbf2b3f973f0f3f04be35bda1bf80bd6abefbbf633f983f223f02bee9bf03bd953f2a3e89bebfbe7440053fc9bf1dbec8"
    "bf9dbfb03e98be8d3ea9bfb6bf8b3f033f423ca5bedcbe063e5ebf52bf02bf143f22bfcebfabbf0abe58bea03f05bf293f0bbe9dbfe73fadbf94bf44bea1be08"
    "bef0bf2cbef1bf8bbe9f3f93bdb93d5f3db93f95bf9bbf1ebf4dbf4f3fab3e43be873e2bc0cb3eb9bf273eb43eb3bf743f713fa1c14a3fa03e2cbe873f863f79"
    "bf49bf6ebea8bcebc03a3f97bf893e443d58bee540023e68bee8bff9bfb83fa4bf583ebf3f663f12bdb9bf5d3f66be3e3e263f9fbef2bf7e3ecebf71bf9c3f81"
    "3e313f13bbf2bd0a3f0f3e353f2c3e9a3ea33ef13e9fbee03ef43f553e833d1fbe0dbe8c3f68bdb43f2f3f2f3f1f3faebf71bf37bfca3e8cbe3abf68bee43db3"
    "3e2a3f963f493f3cbec73f313edc3e9e3f16be5e3fdc3eb43f50be8f3fa93eaa3ed4be2ebf143e98bdc7bf123f2fbed7beecbfe83ebbbf833f77bf033f753f4a"
    "bf6f3e003e6f3e693eff3fb6bec1be873e1c3f103fd93d903f86bead3e543f3a3deebe44bf71bf01bf85bf633e5a3e08be013f5c3f19bd70bf3f3e94be7fbc2c"
    "3f173dc9bf063f94bf1b3ebebec03f823f333e9dbe2ebef3bf073f133e243f36bf7d3f13bfa13fa5bf4b3f1a3f13bf17bfc43f5c3ecabe103ee2be8f3dd9bf80"
    "401f3fa3bfabbf24c008bdd1bf893f0f3f3040153f863d3a3f873f31bf9b3f173f1e3f433eb0bd0bbf393ea8bf2dbf9cbddd3e643f303f063d683f813e1cbe48"
    "bf5a3eb13f613e93bf68bf0d3ec5be8d3f1ebe383fb3bf53bf203f2cbe153f043eb23d9c3e9ebecebfca3c9f3ea6bfa1b9efbf2abf0f3eb8bec9be5c3f1cbfc1";

// The style axes: kSemantic_<axis>_L24 (yue2-research export_dirs.py).
#include "yue2_style_directions.inc"
// Unsupervised PCA basis of model.embed_tokens.weight (probe_embed_pcs.py).
#include "yue2_embed_basis.inc"

int hexv(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    throw std::runtime_error("brosoundml: Yue2Directions: bad hex");
}

std::vector<float> decode(const char* hex, std::size_t want) {
    const std::size_t n = std::strlen(hex) / 4;
    if (n != want) throw std::runtime_error("brosoundml: Yue2Directions: built-in table has the wrong size");
    std::vector<float> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        std::uint32_t b = 0;
        for (int k = 0; k < 4; ++k) b = (b << 4) | static_cast<std::uint32_t>(hexv(hex[4 * i + k]));
        const std::uint32_t u = b << 16;
        std::memcpy(&out[i], &u, 4);
    }
    return out;
}

}  // namespace

Yue2Directions Yue2Directions::builtin() {
    Yue2Directions d;
    d.latent = decode(kLatent, 64);
    d.nar_l21 = decode(kNarL21, 2048);
    d.nar_l9 = decode(kNarL9, 2048);
    // Arrangement: the energy direction at semantic layer 21. |s| >= 3 never
    // ended the song; +1 already flattens the spectrum 7-9x (exp2c), so the
    // clamp stops there.
    d.semantic.push_back({"arrangement", 21, decode(kArL21, 2048), -2.0f, 1.0f});
    // The style axes at semantic layer 24, where they separate from energy
    // (cosine 0.41-0.56 with it). yue2-research exp2c (whole-song steer, 4
    // held-out prompts) and exp3 (a continuation from 60 s, folk and rock):
    //   density  + full band (crest down 6 dB at +1, 4/4), - sparse
    //   timbre   + bright (centroid +1.3 kHz at +1, 4/4), - warm and dark
    // Both clean to -1; at -2 one clip in four breaks, so the floor is -1.5.
    // At +1 the spectrum flattens about 6x, as arrangement's does at its cap.
    // Tempo feel did not raise the onset rate at any scale (0-1 of 4): the
    // tempo is the plan's Q: header, so it is not an axis.
    d.semantic.push_back({"density", 24, decode(kSemantic_density_L24, 2048), -1.5f, 1.0f});
    d.semantic.push_back({"timbre", 24, decode(kSemantic_timbre_L24, 2048), -1.5f, 1.0f});
    // Radio calibration axes (yue2-research/calibrate_radio_axes.py: 4 neutral
    // instrumental bases x 2 seeds, verified on held-out soul + bossa nova):
    //   groove      AR L21 [-1.5, 1.0]  tight groove (+) vs floating ambient (-)
    //               (LOGO 1.00, d' 4.40, cos(timbre) 0.06; flat_x spikes past +1)
    //   valence     AR L24 [-1.5, 1.0]  uplifting major (+) vs melancholic minor (-)
    //               (LOGO 1.00, consistency 0.375, cos(timbre) 0.12; cap +1)
    //   electronic  AR L21 [-1.5, 1.5]  electronic/synth (+) vs acoustic/organic (-)
    //               (d' 3.00, cos(timbre) 0.00; break-free across [-1.5, +1.5])
    d.semantic.push_back({"groove", 21, decode(kSemantic_groove_L21, 2048), -1.5f, 1.0f});
    d.semantic.push_back({"valence", 24, decode(kSemantic_valence_L24, 2048), -1.5f, 1.0f});
    d.semantic.push_back({"electronic", 21, decode(kSemantic_electronic_L21, 2048), -1.5f, 1.5f});
    return d;
}

const Yue2Directions& Yue2Directions::builtin_ref() {
    static const Yue2Directions d = builtin();
    return d;
}

const Yue2SemanticAxis* Yue2Directions::axis(const std::string& name) const {
    for (const auto& a : semantic)
        if (a.name == name) return &a;
    return nullptr;
}

const Yue2EmbedBasis& Yue2EmbedBasis::builtin_ref() {
    static const Yue2EmbedBasis b = [] {
        Yue2EmbedBasis out;
        out.hidden = 2048;
        out.default_slots = 12;
        out.target_rms = kEmbedTargetRms;
        out.mean = decode(kEmbedMean, 2048);
        const char* tbl[8] = {kEmbedPc1, kEmbedPc2, kEmbedPc3, kEmbedPc4,
                              kEmbedPc5, kEmbedPc6, kEmbedPc7, kEmbedPc8};
        out.pcs.reserve(8);
        for (const char* hex : tbl) out.pcs.push_back(decode(hex, 2048));
        return out;
    }();
    return b;
}

}  // namespace brosoundml
